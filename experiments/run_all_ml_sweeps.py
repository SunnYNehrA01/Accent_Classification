import os
import sys
import json
import pandas as pd

# Add project root to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.experiments.ml_sweeps import run_gmm_ubm, run_svm, run_ivector, get_exp_name

if __name__ == "__main__":
    bit_depths = [2, 4, 8]
    schemes = [2, 3, 4, 5]
    models = ["gmm_ubm", "svm", "ivector"]
    
    results = []
    
    for bd in bit_depths:
        for sch in schemes:
            for model in models:
                exp_name = get_exp_name(model, bd, sch)
                metrics_path = f"output_results/metrics/{exp_name}.json"
                
                if os.path.exists(metrics_path):
                    print(f"-> Found existing results for {exp_name}. Loading...")
                    with open(metrics_path, "r") as f:
                        data = json.load(f)
                    acc = data["overall_accuracy"]
                else:
                    print(f"\n=========================================")
                    print(f"Running sweep for {model} at {bd}-bit, scheme {sch}")
                    print(f"=========================================")
                    try:
                        if model == "gmm_ubm":
                            acc = run_gmm_ubm(bit_depth=bd, scheme=sch)
                        elif model == "svm":
                            acc = run_svm(bit_depth=bd, scheme=sch)
                        elif model == "ivector":
                            acc = run_ivector(bit_depth=bd, scheme=sch)
                    except Exception as e:
                        print(f"Error running {exp_name}: {e}")
                        acc = 0.0
                
                results.append({
                    "Model": model,
                    "Bit Depth": bd,
                    "Scheme": sch,
                    "Accuracy": f"{acc * 100:.2f}%"
                })
                
    # Print results summary table
    try:
        df = pd.DataFrame(results)
        print("\n=== SYSTEMATIC ML SWEEPS ACCURACY SUMMARY ===")
        print(df.to_markdown(index=False))
    except Exception:
        print("\n=== SYSTEMATIC ML SWEEPS ACCURACY SUMMARY (Fallback) ===")
        headers = ["Model", "Bit Depth", "Scheme", "Accuracy"]
        print(f"| {' | '.join(headers)} |")
        print(f"| {' | '.join(['---'] * len(headers))} |")
        for row in results:
            print(f"| {row['Model']} | {row['Bit Depth']} | {row['Scheme']} | {row['Accuracy']} |")
