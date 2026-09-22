import json
import os

import src.config  # noqa: F401  (applies optional env-based setup before transformers import)

from src.load_models import load_clip, load_siglip
from data.test_data import load_test_data
from src.evaluate import evaluate

TABLES_DIR = os.path.join("results", "tables")
FIGURES_DIR = os.path.join("results", "figures")


def run():
    print("Loading data...")
    data = load_test_data()
    images = [item["image"] for item in data]
    texts = [item["caption"] for item in data]

    results = {}

    print("\n--- CLIP ---")
    clip_model, clip_proc = load_clip()
    results["CLIP"] = evaluate(clip_model, clip_proc, images, texts)
    print(f"R@1: {results['CLIP']['R@1']:.3f}")
    print(f"R@5: {results['CLIP']['R@5']:.3f}")
    print(f"Time: {results['CLIP']['time']:.2f} sec")

    print("\n--- SigLIP ---")
    sig_model, sig_proc = load_siglip()
    results["SigLIP"] = evaluate(sig_model, sig_proc, images, texts)
    print(f"R@1: {results['SigLIP']['R@1']:.3f}")
    print(f"R@5: {results['SigLIP']['R@5']:.3f}")
    print(f"Time: {results['SigLIP']['time']:.2f} sec")

    save_results(results, num_samples=len(data))
    return results


def save_results(results, num_samples):
    os.makedirs(TABLES_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)

    table_path = os.path.join(TABLES_DIR, "comparison.json")
    with open(table_path, "w") as f:
        json.dump({"num_samples": num_samples, "results": results}, f, indent=2)
    print(f"\nSaved results table to {table_path}")

    try:
        import matplotlib.pyplot as plt

        models = list(results.keys())
        r1 = [results[m]["R@1"] for m in models]
        r5 = [results[m]["R@5"] for m in models]

        x = range(len(models))
        width = 0.35
        plt.figure(figsize=(6, 4))
        plt.bar([i - width / 2 for i in x], r1, width, label="R@1")
        plt.bar([i + width / 2 for i in x], r5, width, label="R@5")
        plt.xticks(list(x), models)
        plt.ylabel("Recall")
        plt.title(f"CLIP vs SigLIP (n={num_samples})")
        plt.legend()
        plt.tight_layout()

        figure_path = os.path.join(FIGURES_DIR, "comparison.png")
        plt.savefig(figure_path)
        print(f"Saved comparison chart to {figure_path}")
    except ImportError:
        print("matplotlib not installed, skipping chart generation")


if __name__ == "__main__":
    run()
