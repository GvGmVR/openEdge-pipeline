import os
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client, Client
from sklearn.tree import DecisionTreeClassifier

class BackgroundLearner:
    def __init__(self):
        load_dotenv()
        url: str = os.environ.get("SUPABASE_URL")
        key: str = os.environ.get("SUPABASE_KEY")
        self.org_id: str = os.environ.get("ORGANIZATION_ID")
        self.supabase: Client = create_client(url, key)

    def extract_rules_from_tree(self, tree, feature_names, variant_id, domain):
        """Parses a Scikit-Learn tree to extract explicit IF-THEN rules."""
        tree_ = tree.tree_
        rules = []

        def recurse(node, current_rule):
            if tree_.feature[node] != -2: # Not a leaf
                feature = feature_names[tree_.feature[node]]
                threshold = tree_.threshold[node]
                
                # Left child (<= threshold)
                left_rule = current_rule.copy()
                left_rule.append((feature, "<=", threshold))
                recurse(tree_.children_left[node], left_rule)
                
                # Right child (> threshold)
                right_rule = current_rule.copy()
                right_rule.append((feature, ">", threshold))
                recurse(tree_.children_right[node], right_rule)
            else: # Leaf node
                # Class 0 is 'PASS', Class 1 is 'FAIL'
                values = tree_.value[node][0]
                fail_count = values[1] if len(values) > 1 else 0
                total = sum(values)
                
                if total > 0:
                    fail_confidence = fail_count / total
                    # If this node predicts FAIL with high confidence and sufficient data
                    if fail_confidence >= 0.80 and total >= 2:
                        # Extract the primary condition causing the failure
                        for feat, op, thresh in current_rule:
                            rules.append({
                                "organization_id": self.org_id,
                                "application_domain": domain,
                                "variant_id": variant_id,
                                "feature": feat,
                                "operator": op,
                                "threshold": float(thresh),
                                "predicted_status": "FAIL",
                                "confidence": float(fail_confidence),
                                "support": int(total)
                            })

        recurse(0,[])
        return rules

    def run_learning_cycle(self):
        print(f"[*] Starting Background Learning Cycle for Org: {self.org_id[:8]}...")
        
        # 1. Fetch denormalized experiment data (Join Experiments, Models, HW)
        res = self.supabase.table("experiments").select(
            "status, variant_id, "
            "models(total_params, num_layers, op_distribution, application_domain), "
            "hardware_profiles(ram_mb)"
        ).eq("organization_id", self.org_id).execute()

        data = res.data
        if not data or len(data) < 5:
            print("[!] Not enough historical data to extract rules. Need at least 5 experiments.")
            return

        # 2. Preprocess data into a flat DataFrame
        flat_data = []
        for row in data:
            model = row["models"]
            hw = row["hardware_profiles"]
            op_dist = model.get("op_distribution", {})
            
            flat_data.append({
                "domain": model["application_domain"],
                "variant_id": row["variant_id"],
                "status": 0 if row["status"] == "PASS" else 1, # 0=PASS, 1=FAIL
                "total_params": model["total_params"],
                "num_layers": model["num_layers"],
                "ram_mb": hw["ram_mb"],
                "Conv": op_dist.get("Conv", 0),
                "MatMul": op_dist.get("MatMul", 0)
            })
            
        df = pd.DataFrame(flat_data)
        all_new_rules =[]

        # 3. Train a Decision Tree per Domain & Variant
        for domain in df["domain"].unique():
            domain_df = df[df["domain"] == domain]
            for variant in domain_df["variant_id"].unique():
                var_df = domain_df[domain_df["variant_id"] == variant]
                
                # Need mixed outcomes to train a tree
                if len(var_df["status"].unique()) < 2:
                    continue 

                features =["total_params", "num_layers", "ram_mb", "Conv", "MatMul"]
                X = var_df[features]
                y = var_df["status"]

                # Max depth 2 to keep rules simple and human-readable
                clf = DecisionTreeClassifier(max_depth=2, random_state=42)
                clf.fit(X, y)

                rules = self.extract_rules_from_tree(clf, features, variant, domain)
                all_new_rules.extend(rules)

        # 4. Push Rules to Database
        if all_new_rules:
            print(f"[+] Extracted {len(all_new_rules)} new Failure Rules. Updating Database...")
            # Clear old rules for this org
            self.supabase.table("global_rules").delete().eq("organization_id", self.org_id).execute()
            # Insert new rules
            self.supabase.table("global_rules").insert(all_new_rules).execute()
            
            for r in all_new_rules:
                print(f"  -> IF {r['feature']} {r['operator']} {r['threshold']:.2f} THEN {r['variant_id']} = FAIL (Conf: {r['confidence']:.0%})")
        else:
            print("[-] No confident rules extracted. System needs more failure data.")

if __name__ == "__main__":
    learner = BackgroundLearner()
    learner.run_learning_cycle()