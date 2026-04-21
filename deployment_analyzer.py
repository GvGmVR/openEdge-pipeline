import os
import onnx
from onnx import shape_inference, numpy_helper, TensorProto
import json
from dataclasses import dataclass, field
from typing import List, Dict, Any

# ONNX Datatype to byte size and string mapping
ONNX_DTYPE_MAP = {
    TensorProto.FLOAT: (4, "float32"),
    TensorProto.FLOAT16: (2, "float16"),
    TensorProto.DOUBLE: (8, "float64"),
    TensorProto.INT8: (1, "int8"),
    TensorProto.UINT8: (1, "uint8"),
    TensorProto.INT16: (2, "int16"),
    TensorProto.INT32: (4, "int32"),
    TensorProto.INT64: (8, "int64"),
    TensorProto.BOOL: (1, "bool"),
}

@dataclass
class HardwareProfile:
    total_ram: float
    available_ram: float
    cache_size: float
    compute_type: str
    num_cores: int
    supported_dtypes: List[str]
    supported_ops: List[str]
    max_tensor_size: int
    memory_bandwidth: float
    execution_provider: str

@dataclass
class RuntimeConstraints:
    max_latency_ms: float = 500.0
    max_memory_mb: float = 512.0
    max_model_size_mb: float = 100.0
    allowed_dtypes: List[str] = field(default_factory=lambda:["float32", "int8"])
    strict_op_support: bool = True

@dataclass
class DeploymentResult:
    # 3.1 Structural Validity
    structural_pass: bool
    structural_issues: List[str]
    opset_version: int
    
    # 3.2 Operator Compatibility
    unsupported_ops: List[str]
    fallback_risks: List[str]
    
    # 3.3 Data Type Compatibility
    dtype_issues: List[Dict[str, str]]
    
    # 3.4 Memory Estimation
    model_memory_mb: float
    activation_peak_mb: float
    peak_memory_mb: float
    device_limit_mb: float
    exceeds_ram: bool
    memory_breakdown: List[Dict[str, Any]]
    
    # 3.5 Tensor Size / Shape Constraints
    abnormal_tensors: List[str]
    shape_risks: List[str]
    
    # 3.6 Latency Estimation
    latency_estimate_class: str
    dominant_layers: List[str]
    
    # 3.7 Compute Intensity / Bottlenecks
    top_bottlenecks: List[str]
    
    # 3.8 Control Flow / Unsupported Patterns
    control_flow_risks: List[str]
    
    # 3.9 Model Complexity
    num_parameters: int
    num_layers: int
    flops_estimate: float
    
    # 3.10 Risk Score & Summary
    risk_score: int
    status: str  # SAFE, RISKY, FAIL
    confidence: str
    primary_failure: str

class DeploymentAnalyzer:
    def __init__(self, hw_profile_path: str):
        with open(hw_profile_path, 'r') as f:
            data = json.load(f)
            self.hw = HardwareProfile(**data)
            
        # Policy Layer Constraints
        self.constraints = RuntimeConstraints(
            max_memory_mb=self.hw.available_ram,
            allowed_dtypes=self.hw.supported_dtypes
        )

    def analyze(self, model_path: str) -> DeploymentResult:
        # ---------------------------------------------------------
        # 3.1 Structural Validity Checks
        # ---------------------------------------------------------
        structural_issues =[]
        try:
            model = onnx.load(model_path)
            inferred_model = shape_inference.infer_shapes(model)
            graph = inferred_model.graph
        except Exception as e:
            return self._build_hard_fail(f"Model parsing/shape inference failed: {str(e)}")

        opset_version = model.opset_import[0].version if model.opset_import else 0
        if opset_version > 21: # Current common max
            structural_issues.append(f"Unsupported opset version: {opset_version}")

        # Connectivity Check
        available_tensors = {init.name for init in graph.initializer}.union({inp.name for inp in graph.input})
        for node in graph.node:
            for inp in node.input:
                if inp and inp not in available_tensors:
                    structural_issues.append(f"Broken connectivity at node '{node.name}': missing input '{inp}'")
            for out in node.output:
                available_tensors.add(out)

        if structural_issues:
            return self._build_hard_fail(" | ".join(structural_issues), opset_version)

        # Base lookups
        value_info = {v.name: v for v in list(graph.value_info) + list(graph.input) + list(graph.output)}
        
        # Tracking Lists
        unsupported_ops, fallback_risks = [],[]
        dtype_issues = []
        abnormal_tensors, shape_risks = [], []
        control_flow_risks =[]
        memory_breakdown = []
        node_costs =[]
        
        total_parameters = 0
        total_weight_mem_bytes = 0
        peak_activation_mem_bytes = 0

        # ---------------------------------------------------------
        # 3.4.A Model Memory (Weights) & 3.9 Parameters
        # ---------------------------------------------------------
        for init in graph.initializer:
            try:
                arr = numpy_helper.to_array(init)
                total_weight_mem_bytes += arr.nbytes
                total_parameters += arr.size
            except:
                pass

        num_layers = len(graph.node)
        total_flops = 0.0

        for node in graph.node:
            # ---------------------------------------------------------
            # 3.2 Operator Compatibility
            # ---------------------------------------------------------
            if node.op_type not in self.hw.supported_ops:
                unsupported_ops.append(node.op_type)
            elif node.op_type in ["Resize", "NonMaxSuppression", "RoIAlign"]:
                fallback_risks.append(f"{node.op_type} (High risk of CPU fallback / slow execution)")

            # ---------------------------------------------------------
            # 3.8 Control Flow / Unsupported Patterns
            # ---------------------------------------------------------
            if node.op_type in ["Loop", "If", "Scan"]:
                control_flow_risks.append(f"Dynamic control flow: {node.op_type}")
            if node.domain and node.domain != "ai.onnx" and node.domain != "":
                control_flow_risks.append(f"Custom domain op: {node.op_type} ({node.domain})")

            node_activation_bytes = 0
            node_elements = 1

            for out_name in node.output:
                if out_name in value_info:
                    v_info = value_info[out_name].type.tensor_type
                    dtype_code = v_info.elem_type
                    bytes_per_elem, dtype_str = ONNX_DTYPE_MAP.get(dtype_code, (4, "unknown"))
                    
                    # ---------------------------------------------------------
                    # 3.3 Data Type Compatibility
                    # ---------------------------------------------------------
                    if dtype_str not in self.constraints.allowed_dtypes:
                        suggestion = "float32" if "float" in dtype_str else "int32"
                        dtype_issues.append({"location": f"Node '{node.name}' ({node.op_type})", "conversion": f"Convert {dtype_str} to {suggestion}"})

                    # ---------------------------------------------------------
                    # 3.5 Tensor Size / Shape Constraints
                    # ---------------------------------------------------------
                    shape_elements = 1
                    is_dynamic = False
                    for dim in v_info.shape.dim:
                        if dim.HasField("dim_value"):
                            shape_elements *= dim.dim_value
                        else:
                            is_dynamic = True
                    
                    if is_dynamic:
                        shape_risks.append(f"Dynamic shape at node '{node.name}' (dangerous for memory pre-allocation)")
                        shape_elements = 1000 # Heuristic fallback for dynamic

                    tensor_size_bytes = shape_elements * bytes_per_elem
                    if tensor_size_bytes > self.hw.max_tensor_size:
                        abnormal_tensors.append(f"Node '{node.name}': {tensor_size_bytes/(1024*1024):.1f} MB exceeds max_tensor_size limit.")

                    node_activation_bytes += tensor_size_bytes
                    node_elements *= shape_elements

            # ---------------------------------------------------------
            # 3.4.B & C Activation & Peak Memory Tracking
            # ---------------------------------------------------------
            if node_activation_bytes > peak_activation_mem_bytes:
                peak_activation_mem_bytes = node_activation_bytes
            
            if node_activation_bytes > 0:
                memory_breakdown.append({"node": node.name or node.op_type, "memory_mb": node_activation_bytes / (1024*1024)})

            # ---------------------------------------------------------
            # 3.6 & 3.7 Compute Intensity / Latency Heuristics
            # ---------------------------------------------------------
            # Heuristic: compute_cost = f(op_type, input_size)
            multiplier = 50.0 if node.op_type in ["Conv", "MatMul", "Gemm"] else 1.0
            cost = node_elements * multiplier
            total_flops += cost
            node_costs.append({"name": f"{node.op_type}_{node.name or 'id'}", "cost": cost})

        # Process Metrics
        model_memory_mb = total_weight_mem_bytes / (1024 * 1024)
        activation_peak_mb = peak_activation_mem_bytes / (1024 * 1024)
        peak_memory_mb = model_memory_mb + activation_peak_mb
        exceeds_ram = peak_memory_mb > self.constraints.max_memory_mb

        memory_breakdown = sorted(memory_breakdown, key=lambda x: x["memory_mb"], reverse=True)[:5] # Top 5 to keep clean
        
        node_costs.sort(key=lambda x: x["cost"], reverse=True)
        top_bottlenecks = [n["name"] for n in node_costs[:3]]
        dominant_layers = [n["name"] for n in node_costs[:5]]

        if total_flops > 1e9: latency_estimate_class = "HIGH"
        elif total_flops > 1e7: latency_estimate_class = "MEDIUM"
        else: latency_estimate_class = "LOW"

        # ---------------------------------------------------------
        # 3.10 Deployment Risk Score Aggregation
        # ---------------------------------------------------------
        risk_score = 0
        primary_fail = "NONE"
        unique_unsupported = list(set(unsupported_ops))
        
        if exceeds_ram:
            risk_score += 100
            primary_fail = "MEMORY EXCEEDED"
        if unique_unsupported and self.constraints.strict_op_support:
            risk_score += 100
            primary_fail = primary_fail if primary_fail != "NONE" else "UNSUPPORTED OPS"
        if dtype_issues:
            risk_score += 40
        if shape_risks:
            risk_score += 30
        if latency_estimate_class == "HIGH":
            risk_score += 20
        if control_flow_risks:
            risk_score += 30

        risk_score = min(risk_score, 100)
        status = "FAIL" if risk_score >= 100 else ("RISKY" if risk_score >= 50 else "SAFE")
        confidence = "HIGH" if not shape_risks else "MEDIUM"

        return DeploymentResult(
            structural_pass=True, structural_issues=[], opset_version=opset_version,
            unsupported_ops=unique_unsupported, fallback_risks=list(set(fallback_risks)),
            dtype_issues=dtype_issues,
            model_memory_mb=model_memory_mb, activation_peak_mb=activation_peak_mb,
            peak_memory_mb=peak_memory_mb, device_limit_mb=self.constraints.max_memory_mb,
            exceeds_ram=exceeds_ram, memory_breakdown=memory_breakdown,
            abnormal_tensors=abnormal_tensors, shape_risks=list(set(shape_risks)),
            latency_estimate_class=latency_estimate_class, dominant_layers=dominant_layers,
            top_bottlenecks=top_bottlenecks, control_flow_risks=list(set(control_flow_risks)),
            num_parameters=total_parameters, num_layers=num_layers, flops_estimate=total_flops,
            risk_score=risk_score, status=status, confidence=confidence, primary_failure=primary_fail
        )

    def _build_hard_fail(self, reason: str, opset: int = 0) -> DeploymentResult:
        return DeploymentResult(
            structural_pass=False, structural_issues=[reason], opset_version=opset,
            unsupported_ops=[], fallback_risks=[], dtype_issues=[],
            model_memory_mb=0, activation_peak_mb=0, peak_memory_mb=0,
            device_limit_mb=self.hw.available_ram, exceeds_ram=False, memory_breakdown=[],
            abnormal_tensors=[], shape_risks=[], latency_estimate_class="UNKNOWN",
            dominant_layers=[], top_bottlenecks=[], control_flow_risks=[],
            num_parameters=0, num_layers=0, flops_estimate=0.0,
            risk_score=100, status="FAIL", confidence="HIGH", primary_failure="STRUCTURAL"
        )