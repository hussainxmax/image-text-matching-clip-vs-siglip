import sys
sys.path.insert(0, "D:\\python_packages")

from src.load_models import load_clip, load_siglip
from data.test_data import load_test_data
from src.evaluate import evaluate

print("Loading data...")
data = load_test_data()

images = [item["image"] for item in data]
texts = [item["caption"] for item in data]


print("\n--- CLIP ---")
clip_model, clip_proc = load_clip()
clip_results = evaluate(clip_model, clip_proc, images, texts)

print(f"R@1: {clip_results['R@1']:.3f}")
print(f"R@5: {clip_results['R@5']:.3f}")
print(f"Time: {clip_results['time']:.2f} sec")


print("\n--- SigLIP ---")
sig_model, sig_proc = load_siglip()
sig_results = evaluate(sig_model, sig_proc, images, texts)

print(f"R@1: {sig_results['R@1']:.3f}")
print(f"R@5: {sig_results['R@5']:.3f}")
print(f"Time: {sig_results['time']:.2f} sec")