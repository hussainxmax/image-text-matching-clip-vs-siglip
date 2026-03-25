import sys
sys.path.insert(0, "D:\\python_packages")

from src.load_models import load_clip

print("Loading CLIP...")
model, processor = load_clip()
print("Done.")