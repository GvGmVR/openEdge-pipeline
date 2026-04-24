import os
import time
import json
import psutil
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_dynamic, 
    quantize_static, 
    QuantType, 
    QuantFormat, 
    CalibrationDataReader
)
from dataclasses import dataclass
from typing import List, Dict, Tuple

@dataclass
class OptimizationPolicy:
    max_latency_ms: float
    max_memory_mb: float
    max_model_size_mb: float
    min_accuracy_threshold: float
    optimization_goal: str  # "latency", "memory", "balanced"
    num_validation_samples: int

@dataclass
class VariantResult:
    variant_id: str
    model_path: str
    latency_ms: float
    memory_mb: float
    accuracy_score: float
    delta_accuracy: float = 0.0
    status: str = "PENDING"
    error_msg: str = ""

# Required for Static Quantization
class DummyDataReader(CalibrationDataReader):
    def __init__(self, dataset: List[Dict[str, np.ndarray]]):
        self.dataset = iter(dataset)
        
    def get_next(self):
        try:
            return next(self.dataset)
        except StopIteration:
            return None

class VariantExplorer:
    def __init__(self, policy_path: str):
        with open(policy_path, 'r') as f:
            data = json.load(f)
            self.policy = OptimizationPolicy(**data)
        
        self.variants_dir = "variants"
        os.makedirs(self.variants_dir, exist_ok=True)

    def _generate_dummy_dataset(self, model_path: str) -> List[Dict[str, np.ndarray]]:
        """Generates dummy inputs based on the ONNX graph's input shapes."""
        session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        inputs_meta = session.get_inputs()
        
        dataset =[]
        for _ in range(self.policy.num_validation_samples):
            sample = {}
            for inp in inputs_meta:
                # Replace dynamic axes with 1
                shape =[dim if isinstance(dim, int) else 1 for dim in inp.shape]
                
                if inp.type == 'tensor(float)': dtype = np.float32
                elif inp.type == 'tensor(int64)': dtype = np.int64
                else: dtype = np.float32 # fallback
                
                # Use a deterministic seed for consistency in calibration
                np.random.seed(42)
                sample[inp.name] = np.random.randn(*shape).astype(dtype)
            dataset.append(sample)
        return dataset

    def _evaluate_model(self, model_path: str, dataset: List[Dict[str, np.ndarray]]) -> Tuple[float, float, List[List[np.ndarray]], str]:
        """Runs inference, measures avg latency, peak memory, and returns outputs."""
        try:
            process = psutil.Process(os.getpid())
            mem_before = process.memory_info().rss
            
            session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
            outputs =[]
            
            # Warmup
            for _ in range(2):
                session.run(None, dataset[0])
            
            start_time = time.time()
            peak_mem = 0
            
            for sample in dataset:
                out = session.run(None, sample)
                outputs.append(out)
                current_mem = process.memory_info().rss
                if current_mem > peak_mem:
                    peak_mem = current_mem
                    
            end_time = time.time()
            
            avg_latency_ms = ((end_time - start_time) / len(dataset)) * 1000
            used_mem_mb = (peak_mem - mem_before) / (1024 * 1024)
            model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
            total_memory_mb = used_mem_mb + model_size_mb
            
            return avg_latency_ms, total_memory_mb, outputs, ""
        except Exception as e:
            return 0.0, 0.0, [], str(e)

    def _calculate_accuracy(self, baseline_outputs: List[List[np.ndarray]], variant_outputs: List[List[np.ndarray]]) -> float:
        """Calculates cosine similarity as an accuracy proxy when ground truth labels are missing."""
        similarities =[]
        for base_out, var_out in zip(baseline_outputs, variant_outputs):
            for b_tensor, v_tensor in zip(base_out, var_out):
                b_flat, v_flat = b_tensor.flatten(), v_tensor.flatten()
                
                if np.all(b_flat == 0) and np.all(v_flat == 0):
                    similarities.append(1.0)
                    continue
                
                norm_b = np.linalg.norm(b_flat)
                norm_v = np.linalg.norm(v_flat)
                
                if norm_b == 0 or norm_v == 0:
                    similarities.append(0.0)
                else:
                    cos_sim = np.dot(b_flat, v_flat) / (norm_b * norm_v)
                    similarities.append(float(cos_sim))
                    
        return max(0.0, sum(similarities) / len(similarities))

    def run_exploration(self, baseline_model_path: str, skip_variants: List[str] = None):
        """Runs the exploration. Accepts a skip list from Phase 3 Intelligence Layer."""
        if skip_variants is None:
            skip_variants =[]

        # Step 1: Baseline Evaluation
        print("\n[Phase 2] Step 1: Evaluating Baseline...")
        dataset = self._generate_dummy_dataset(baseline_model_path)
        base_lat, base_mem, base_outs, err = self._evaluate_model(baseline_model_path, dataset)
        
        if err:
            raise RuntimeError(f"Baseline model failed to execute: {err}")
            
        results =[]
        
        # Ensure Baseline is checked against constraints!
        base_status = "PASS"
        base_err = ""
        if base_lat > self.policy.max_latency_ms or base_mem > self.policy.max_memory_mb:
            base_status = "FAIL"
            base_err = "Baseline breached constraints (Latency/Memory limit)."

        baseline_result = VariantResult(
            variant_id="baseline_fp32", model_path=baseline_model_path,
            latency_ms=base_lat, memory_mb=base_mem,
            accuracy_score=1.0, delta_accuracy=0.0,
            status=base_status, error_msg=base_err
        )
        results.append(baseline_result)
        
        # Step 2: Variant Generation
        print("[Phase 2] Step 2: Generating Variants (Dynamic & Static Quantization)...")
        variants_to_test =[]
        
        # 2A. Dynamic Quantization (Restricted to safe ops to prevent ConvInteger error)
        v1_path = os.path.join(self.variants_dir, "v1_int8_dynamic.onnx")
        try:
            quantize_dynamic(
                baseline_model_path, 
                v1_path, 
                weight_type=QuantType.QInt8,
                op_types_to_quantize=['MatMul', 'Gemm', 'Gather', 'Attention'] # Excludes Conv
            )
            variants_to_test.append(("v1_int8_dynamic", v1_path))
        except Exception as e:
            print(f"  [!] Dynamic Quantization failed: {e}")

        # 2B. Static Quantization (Properly supports CNNs / Conv layers)
        v2_path = os.path.join(self.variants_dir, "v2_int8_static.onnx")
        try:
            # Requires a data reader for calibration
            calib_dataset = self._generate_dummy_dataset(baseline_model_path)
            data_reader = DummyDataReader(calib_dataset)
            
            quantize_static(
                model_input=baseline_model_path,
                model_output=v2_path,
                calibration_data_reader=data_reader,
                quant_format=QuantFormat.QOperator, # Converts Conv to QLinearConv (CPU Safe)
                op_types_to_quantize=['Conv', 'MatMul', 'Gemm'],
                weight_type=QuantType.QInt8,
                per_channel=False
            )
            variants_to_test.append(("v2_int8_static", v2_path))
        except Exception as e:
            print(f"  [!] Static Quantization failed: {e}")

        # Step 3 & 4: Execution & Accuracy Evaluation
        print(f"[Phase 2] Step 3 & 4: Executing and Validating {len(variants_to_test)} Variants...")
        for var_id, var_path in variants_to_test:
            
            # ---> NEW PHASE 3 LOGIC <---
            if var_id in skip_variants:
                print(f"  [i] Skipping '{var_id}' based on historical DB recommendations.")
                results.append(VariantResult(
                    variant_id=var_id, 
                    model_path=var_path, 
                    latency_ms=0.0, 
                    memory_mb=0.0, 
                    accuracy_score=0.0, 
                    status="SKIPPED", 
                    error_msg="Pruned by Intelligence Layer"
                ))
                continue

            lat, mem, outs, err = self._evaluate_model(var_path, dataset)
            
            if err:
                results.append(VariantResult(variant_id=var_id, model_path=var_path, latency_ms=0, memory_mb=0, accuracy_score=0, status="FAIL", error_msg=err.splitlines()[0]))
                continue
                
            acc = self._calculate_accuracy(base_outs, outs)
            delta = acc - 1.0 
            
            status = "PASS"
            err_msgs =[]
            if lat > self.policy.max_latency_ms: err_msgs.append("Latency > Limit")
            if mem > self.policy.max_memory_mb: err_msgs.append("Memory > Limit")
            if acc < self.policy.min_accuracy_threshold: err_msgs.append(f"Accuracy ({acc:.2f}) < Threshold ({self.policy.min_accuracy_threshold})")
            
            if err_msgs:
                status = "FAIL"
                
            results.append(VariantResult(
                variant_id=var_id, model_path=var_path, latency_ms=lat, memory_mb=mem, 
                accuracy_score=acc, delta_accuracy=delta, status=status, error_msg=" | ".join(err_msgs)
            ))

        # Step 5 & 6: Filtering & Multi-objective Scoring
        print("[Phase 2] Step 5 & 6: Filtering & Scoring...")
        valid_variants =[r for r in results if r.status == "PASS"]
        
        if self.policy.optimization_goal == "latency": w_lat, w_mem, w_acc = 0.6, 0.2, 0.2
        elif self.policy.optimization_goal == "memory": w_lat, w_mem, w_acc = 0.2, 0.6, 0.2
        else: w_lat, w_mem, w_acc = 0.4, 0.3, 0.3 # balanced

        scores = {}
        for r in valid_variants:
            lat_score = base_lat / r.latency_ms if r.latency_ms > 0 else 0
            mem_score = base_mem / r.memory_mb if r.memory_mb > 0 else 0
            acc_score = r.accuracy_score
            scores[r.variant_id] = (w_lat * lat_score) + (w_mem * mem_score) + (w_acc * acc_score)

        sorted_variants = sorted(valid_variants, key=lambda x: scores.get(x.variant_id, 0), reverse=True)
        
        return baseline_result, sorted_variants, results