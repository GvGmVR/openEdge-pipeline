import os
import math
import json
import hashlib
import onnx
from onnx import numpy_helper
from supabase import create_client, Client
from typing import Dict, Any, List

class IntelligenceLayer:
    def __init__(self):
        url: str = os.environ.get("SUPABASE_URL")
        key: str = os.environ.get("SUPABASE_KEY")
        self.org_id: str = os.environ.get("ORGANIZATION_ID")
        
        if not url or not key:
            raise ValueError("SUPABASE_URL and SUPABASE_KEY must be set in .env")
        if not self.org_id:
            raise ValueError("ORGANIZATION_ID must be set in .env for Multi-Tenant Isolation")
            
        self.supabase: Client = create_client(url, key)

    def extract_model_dna(self, model_path: str, domain: str) -> Dict[str, Any]:
        with open(model_path, "rb") as f:
            model_hash = hashlib.sha256(f.read()).hexdigest()

        model = onnx.load(model_path)
        graph = model.graph
        
        total_params = 0
        for init in graph.initializer:
            try:
                arr = numpy_helper.to_array(init)
                total_params += arr.size
            except:
                pass

        op_counts = {}
        for node in graph.node:
            op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1
            
        num_layers = len(graph.node)
        conv_count = op_counts.get("Conv", 0) + op_counts.get("ConvInteger", 0) + op_counts.get("QLinearConv", 0)
        matmul_count = op_counts.get("MatMul", 0) + op_counts.get("Gemm", 0)

        # 1. New Missing Implementations: Resolution & Flops Proxy
        input_resolution =[]
        for inp in graph.input:
            shape =[d.dim_value for d in inp.type.tensor_type.shape.dim if d.HasField("dim_value")]
            if shape: input_resolution.append(shape)
            
        flops_proxy = total_params * 2.0 # simplified heuristic

        params_norm = min(math.log1p(total_params) / 20.0, 1.0) 
        layers_norm = min(num_layers / 1000.0, 1.0)
        conv_ratio = conv_count / max(num_layers, 1)
        matmul_ratio = matmul_count / max(num_layers, 1)
        feature_vector =[params_norm, layers_norm, conv_ratio, matmul_ratio]

        return {
            "model_hash": model_hash,
            "application_domain": domain,
            "total_params": total_params,
            "flops_estimate": flops_proxy,
            "input_resolution": input_resolution,
            "num_layers": num_layers,
            "op_distribution": op_counts,
            "feature_vector": feature_vector
        }

    def get_recommendations(self, dna: Dict[str, Any], hw_profile: Dict[str, Any]) -> Dict[str, Any]:
        try:
            skip_variants = set()
            insights =[]

            # ==========================================
            # STEP A: Apply Global Decision Tree Rules
            # ==========================================
            rules_res = self.supabase.table("global_rules")\
                .select("*").eq("organization_id", self.org_id)\
                .eq("application_domain", dna["application_domain"]).execute()
            
            for rule in rules_res.data:
                # Map rule feature to DNA or HW Profile
                val = None
                if rule["feature"] in dna: val = dna[rule["feature"]]
                elif rule["feature"] in dna["op_distribution"]: val = dna["op_distribution"][rule["feature"]]
                elif rule["feature"] == "ram_mb": val = hw_profile.get("available_ram", 0)
                
                if val is not None:
                    # Evaluate threshold
                    if (rule["operator"] == "<=" and val <= rule["threshold"]) or \
                       (rule["operator"] == ">" and val > rule["threshold"]):
                        skip_variants.add(rule["variant_id"])
                        insights.append(f"[Rule Trigger] Skipping {rule['variant_id']}: {rule['feature']} ({val}) {rule['operator']} {rule['threshold']}")

            # ==========================================
            # STEP B: KNN Similarity Search
            # ==========================================
            res = self.supabase.rpc("match_models", {
                "query_embedding": dna["feature_vector"],
                "match_threshold": 0.85,
                "match_count": 5,
                "target_org_id": self.org_id,
                "target_domain": dna["application_domain"]
            }).execute()
            
            similar_models = res.data
            if not similar_models:
                insights.append("No similar models found in DB.")
                return {"skip_variants": list(skip_variants), "priority_variants":[], "insight": " | ".join(insights)}

            # ==========================================
            # STEP C: UCB Mathematical Variant Ranking
            # ==========================================
            model_ids = [m["id"] for m in similar_models]
            exp_res = self.supabase.table("experiments")\
                .select("variant_id, status, latency_ms, memory_mb")\
                .in_("model_id", model_ids).eq("organization_id", self.org_id).execute()
                
            history = exp_res.data
            
            # Group stats
            stats = {}
            for row in history:
                v = row["variant_id"]
                if v not in stats: stats[v] = {"pass": 0, "total": 0, "lat": [], "mem":[]}
                stats[v]["total"] += 1
                if row["status"] == "PASS":
                    stats[v]["pass"] += 1
                    stats[v]["lat"].append(row["latency_ms"])
                    stats[v]["mem"].append(row["memory_mb"])

            # Extract baseline metrics for calculation
            base_lat = sum(stats.get("baseline_fp32", {}).get("lat", [1])) / max(len(stats.get("baseline_fp32", {}).get("lat", [1])), 1)
            base_mem = sum(stats.get("baseline_fp32", {}).get("mem", [1])) / max(len(stats.get("baseline_fp32", {}).get("mem", [1])), 1)

            # Calculate UCB Score: Success * Speedup * Compression
            ranked_variants =[]
            for v, s in stats.items():
                if v == "baseline_fp32": continue
                
                sr = s["pass"] / s["total"]
                if sr == 0.0 and s["total"] >= 2:
                    skip_variants.add(v)
                    continue

                avg_lat = sum(s["lat"]) / max(len(s["lat"]), 1) if s["lat"] else base_lat
                avg_mem = sum(s["mem"]) / max(len(s["mem"]), 1) if s["mem"] else base_mem
                
                speedup = base_lat / avg_lat if avg_lat > 0 else 1.0
                compression = base_mem / avg_mem if avg_mem > 0 else 1.0
                
                ucb_score = sr * speedup * compression
                ranked_variants.append((v, ucb_score))

            # Sort by highest UCB score
            ranked_variants.sort(key=lambda x: x[1], reverse=True)
            priority_variants = [r[0] for r in ranked_variants]

            insights.append(f"Analyzed {len(similar_models)} models. UCB Prioritized: {priority_variants[:2]}.")
            return {"skip_variants": list(skip_variants), "priority_variants": priority_variants, "insight": " | ".join(insights)}
            
        except Exception as e:
            return {"skip_variants":[], "priority_variants":[], "insight": f"Intelligence offline: {e}"}

    def log_results(self, dna: Dict[str, Any], hw_profile: Dict[str, Any], results: List[Any]):
        try:
            hw_hash = hashlib.md5(json.dumps(hw_profile, sort_keys=True).encode()).hexdigest()
            hw_res = self.supabase.table("hardware_profiles").upsert({
                "organization_id": self.org_id,
                "hw_hash": hw_hash, 
                "name": hw_profile.get("name", "generic"), 
                "ram_mb": hw_profile.get("available_ram", 512),
                "compute_type": hw_profile.get("compute_type", "CPU"),       # NEW
                "supported_ops": hw_profile.get("supported_ops",[])         # NEW
            }, on_conflict="organization_id, hw_hash").execute()
            
            hw_id = hw_res.data[0]["id"]

            model_res = self.supabase.table("models").upsert({
                "organization_id": self.org_id,
                "model_hash": dna["model_hash"],
                "application_domain": dna["application_domain"],
                "total_params": dna["total_params"],
                "flops_estimate": dna["flops_estimate"],                     # NEW
                "input_resolution": dna["input_resolution"],                 # NEW
                "num_layers": dna["num_layers"],
                "op_distribution": dna["op_distribution"],
                "feature_vector": dna["feature_vector"]
            }, on_conflict="organization_id, model_hash").execute()
            
            model_id = model_res.data[0]["id"]

            experiments =[]
            for r in results:
                experiments.append({
                    "organization_id": self.org_id,
                    "model_id": model_id,
                    "hw_id": hw_id,
                    "variant_id": r.variant_id,
                    "latency_ms": r.latency_ms,
                    "memory_mb": r.memory_mb,
                    "accuracy_score": r.accuracy_score,
                    "status": r.status,
                    "error_message": r.error_msg
                })
            
            self.supabase.table("experiments").insert(experiments).execute()
            print(f"[+] Successfully logged {len(results)} experiments to DB.")
        except Exception as e:
            print(f"[-] Failed to log results to Supabase: {e}")