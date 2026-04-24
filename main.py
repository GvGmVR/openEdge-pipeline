import argparse
import json
import os
from dotenv import load_dotenv

from deployment_analyzer import DeploymentAnalyzer
from variant_explorer import VariantExplorer
from intelligence_layer import IntelligenceLayer

def print_phase1_outputs(result):
    print("\n" + "="*70)
    print(" PHASE 1: 4.1 STRUCTURED JSON OUTPUT (Summarized)")
    print("="*70)
    
    json_output = {
        "status": result.status,
        "reason": result.primary_failure if result.primary_failure != "NONE" else "Passed constraints",
        "peak_memory_mb": round(result.peak_memory_mb, 2),
        "device_limit_mb": round(result.device_limit_mb, 2),
        "unsupported_ops": result.unsupported_ops,
        "dtype_issues": [d["location"] for d in result.dtype_issues],
        "latency_estimate": result.latency_estimate_class,
        "bottlenecks": result.top_bottlenecks,
        "risk_score": result.risk_score
    }
    print(json.dumps(json_output, indent=2))

    print("\n" + "="*70)
    print(" PHASE 1: 4.2 COMPREHENSIVE HUMAN-READABLE REPORT")
    print("="*70)
    
    print("3.1 Structural Validity Checks")
    print(f"  - Status: {'PASS' if result.structural_pass else 'FAIL'}")
    print(f"  - Opset Version: {result.opset_version}")
    if result.structural_issues:
        for issue in result.structural_issues:
            print(f"  - [!] {issue}")

    print("\n3.2 Operator Compatibility")
    if result.unsupported_ops:
        print(f"  -[FAIL] Unsupported ops: {', '.join(result.unsupported_ops)}")
    else:
        print("  - [PASS] All ops fully supported.")
    if result.fallback_risks:
        print(f"  - [WARN] Fallback risk (suboptimal execution): {', '.join(result.fallback_risks)}")

    print("\n3.3 Data Type Compatibility")
    if result.dtype_issues:
        for issue in result.dtype_issues:
            print(f"  - [WARN] Incompatible dtype at {issue['location']}. Suggested: {issue['conversion']}")
    else:
        print("  - [PASS] Tensor dtypes match supported limits.")

    print("\n3.4 Memory Estimation (CRITICAL)")
    print(f"  - A. Model Memory (Weights): {result.model_memory_mb:.2f} MB")
    print(f"  - B. Activation Peak Mem:    {result.activation_peak_mb:.2f} MB")
    print(f"  - C. Total Peak Memory:      {result.peak_memory_mb:.2f} MB")
    print(f"  - Exceeds Device RAM?        {'YES (FAIL)' if result.exceeds_ram else 'NO (PASS)'}")
    if result.memory_breakdown:
        print("  - Top Memory Consumers (per node activation):")
        for mb in result.memory_breakdown:
            print(f"      * {mb['node']}: {mb['memory_mb']:.2f} MB")

    print("\n3.5 Tensor Size / Shape Constraints")
    if result.abnormal_tensors:
        for ab in result.abnormal_tensors:
            print(f"  - [FAIL] Abnormal size: {ab}")
    if result.shape_risks:
        print(f"  - [WARN] Risk flags: {', '.join(result.shape_risks[:3])}" + ("..." if len(result.shape_risks)>3 else ""))
    if not result.abnormal_tensors and not result.shape_risks:
        print("  - [PASS] Tensor sizes and shapes are static and within limits.")

    print("\n3.6 Latency Estimation")
    print(f"  - Estimated Class: {result.latency_estimate_class}")
    print(f"  - Dominant Layers: {', '.join(result.dominant_layers)}")

    print("\n3.7 Compute Intensity / Bottleneck Detection")
    if result.top_bottlenecks:
        print(f"  - Top 3 Bottlenecks: {', '.join(result.top_bottlenecks)}")

    print("\n3.8 Control Flow / Unsupported Patterns")
    if result.control_flow_risks:
        for cf in result.control_flow_risks:
            print(f"  -[WARN] High-risk flag: {cf}")
    else:
        print("  - [PASS] No loops or dynamic control flow detected.")

    print("\n3.9 Model Complexity Metrics")
    print(f"  - Number of Parameters: {result.num_parameters:,}")
    print(f"  - Number of Layers:     {result.num_layers}")
    print(f"  - Heuristic FLOPs Est:  {result.flops_estimate:,.0f}")

    print("\n3.10 Deployment Risk Score")
    print(f"  - Score:    {result.risk_score} / 100")
    print(f"  - Category: {result.status}")

    print("\n" + "="*70)
    print(" PHASE 1: 4.3 DECISION OUTPUT")
    print("="*70)
    print(f"DEPLOYABLE:       {'YES' if result.status != 'FAIL' else 'NO'}")
    print(f"CONFIDENCE:       {result.confidence}")
    print(f"PRIMARY FAILURE:  {result.primary_failure}")
    print("="*70 + "\n")


def print_phase2_outputs(baseline, sorted_variants, all_results):
    print("\n" + "="*70)
    print(" PHASE 2: DYNAMIC VARIANT EXPLORATION")
    print("="*70)
    
    print("\nPHASE 2: 4.1 Per-Variant Report")
    for r in all_results:
        report = {
            "variant_id": r.variant_id,
            "latency_ms": round(r.latency_ms, 2),
            "memory_mb": round(r.memory_mb, 2),
            "accuracy_score": round(r.accuracy_score, 4),
            "delta_accuracy": round(r.delta_accuracy, 4),
            "status": r.status
        }
        if r.error_msg: report["error"] = r.error_msg
        print(json.dumps(report, indent=2))

    best = sorted_variants[0] if sorted_variants else None
    
    print("\nPHASE 2: 4.2 Final Decision Output")
    if best:
        decision = {
            "best_variant": best.variant_id,
            "reason": "Best tradeoff within accuracy threshold based on goal",
            "baseline_latency_ms": round(baseline.latency_ms, 2),
            "optimized_latency_ms": round(best.latency_ms, 2),
            "baseline_memory_mb": round(baseline.memory_mb, 2),
            "optimized_memory_mb": round(best.memory_mb, 2),
            "accuracy_drop_pct": round(abs(best.delta_accuracy) * 100, 2)
        }
        print(json.dumps(decision, indent=2))
    else:
        print("[-] No variants passed constraints.")

    print("\nPHASE 2: 4.3 Tradeoff Summary")
    if len(sorted_variants) > 1:
        fastest = min(sorted_variants, key=lambda x: x.latency_ms)
        smallest = min(sorted_variants, key=lambda x: x.memory_mb)
        most_accurate = max(sorted_variants, key=lambda x: x.accuracy_score)
        
        print(f"  - Fastest:       {fastest.variant_id} ({fastest.latency_ms:.2f} ms)")
        print(f"  - Smallest Mem:  {smallest.variant_id} ({smallest.memory_mb:.2f} MB)")
        print(f"  - Most Accurate: {most_accurate.variant_id} (Score: {most_accurate.accuracy_score:.4f})")
    elif len(sorted_variants) == 1:
        print(f"  - Only one variant passed constraints: {best.variant_id}")
    else:
        print("  - N/A")

    print("\nPHASE 2: 4.4 Deployment Recommendation")
    print(f"DEPLOYABLE:          {'YES' if best else 'NO'}")
    print(f"RECOMMENDED_VARIANT: {best.variant_id if best else 'NONE'}")
    print(f"CONFIDENCE:          {'HIGH' if best else 'LOW'}")
    print("="*70 + "\n")


def main():
    # Load Environment Variables (Supabase URL, Key, Org ID)
    load_dotenv()

    parser = argparse.ArgumentParser(description="Deterministic Deployment Analyzer & Intelligence Explorer")
    parser.add_argument("--model", type=str, default="model.onnx", help="Path to ONNX model")
    parser.add_argument("--profile", type=str, default="profiles/edge_cpu_profile.json", help="HW Profile JSON")
    parser.add_argument("--policy", type=str, default="profiles/optimization_policy.json", help="Opt Policy JSON")
    parser.add_argument("--domain", type=str, default="CV", choices=["CV", "NLP", "GenAI", "Audio", "Other"], help="Application Domain for multi-tenant intelligence isolation")
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f"[!] Model not found: {args.model}. Please place an ONNX model here.")
        return

    # Load Hardware Profile directly for Intelligence Layer
    with open(args.profile, 'r') as f:
        hw_profile_data = json.load(f)

    # ---------------------------------------------------------
    # PHASE 3 (INFERENCE): Pre-run Organizational Intelligence
    # ---------------------------------------------------------
    print("\n" + "="*70)
    print(" PHASE 3: ORGANIZATIONAL INTELLIGENCE LAYER (Inference)")
    print("="*70)
    try:
        intelligence = IntelligenceLayer()
        print(f"[i] Extracting Model DNA (Domain: {args.domain})...")
        # We pass args.domain to the extractor so the DB knows where to bucket it
        dna = intelligence.extract_model_dna(args.model, args.domain)
        
        print("[i] Querying Database for Historical Multi-Tenant Patterns...")
        recommendations = intelligence.get_recommendations(dna, hw_profile_data)
        
        print(json.dumps(recommendations, indent=2))
        skip_list = recommendations.get("skip_variants", [])
    except Exception as e:
        print(f"  [!] Intelligence Layer Offline or Not Configured: {e}")
        print("  [i] Defaulting to full exploration space.")
        intelligence = None
        dna = None
        skip_list =[]

    # ---------------------------------------------------------
    # RUN PHASE 1: Static Analyzer
    # ---------------------------------------------------------
    print(f"\n[i] Initializing Static Analyzer Engine...")
    print(f"  > Target Model: {args.model}")
    print(f"  > Hardware Profile: {args.profile}")
    
    analyzer = DeploymentAnalyzer(hw_profile_path=args.profile)
    p1_result = analyzer.analyze(args.model)
    print_phase1_outputs(p1_result)

    # Halt pipeline if Phase 1 structurally fails
    if p1_result.status == "FAIL" and p1_result.primary_failure == "STRUCTURAL":
        print("\n[!] Structural failure detected in Phase 1. Halting pipeline. Cannot proceed to execution.\n")
        return
    elif p1_result.status == "FAIL":
        print("\n[!] Constraints breached in Phase 1 (e.g. Memory/Ops), but structural integrity is intact.")
        print("[i] Proceeding to Phase 2 to see if optimization variants can rescue deployability...\n")
    else:
        print("\n[i] Static check passed constraints. Proceeding to Phase 2 Execution...\n")

    # ---------------------------------------------------------
    # RUN PHASE 2: Variant Explorer
    # ---------------------------------------------------------
    print(f"  > Optimization Policy: {args.policy}")
    explorer = VariantExplorer(policy_path=args.policy)
    
    # We pass the skip_list from Phase 3 here
    baseline, sorted_variants, all_results = explorer.run_exploration(args.model, skip_variants=skip_list)
    
    print_phase2_outputs(baseline, sorted_variants, all_results)

    # ---------------------------------------------------------
    # PHASE 3 (LOGGING): Post-run Organizational Learning
    # ---------------------------------------------------------
    if intelligence and dna:
        print("\n" + "="*70)
        print(" PHASE 3: ORGANIZATIONAL INTELLIGENCE LAYER (Logging)")
        print("="*70)
        intelligence.log_results(dna, hw_profile_data, all_results)
        print("[+] Intelligence cycle complete.\n")

if __name__ == "__main__":
    main()