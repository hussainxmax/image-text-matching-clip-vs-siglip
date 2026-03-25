import sys
sys.path.insert(0, "D:\\python_packages")

from PIL import Image
from src.load_models import load_siglip

print("Loading SigLIP...")

model, processor = load_siglip()

image = Image.open("data/test_images/dog1.jpg")
texts = ["a dog", "a car", "a plane"]

inputs = processor(images=image, text=texts, return_tensors="pt", padding=True)

outputs = model(**inputs)

print("Done.")