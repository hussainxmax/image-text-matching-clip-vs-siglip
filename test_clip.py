import os
os.environ["HF_HOME"] = "D:\\hf_cache"
os.environ["TRANSFORMERS_CACHE"] = "D:\\hf_cache"

import sys
sys.path.insert(0, "D:\\python_packages")

import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

print("START")

# load model
print("MODEL LOADING")
model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

# load local image
print("IMAGE LOADING")
image = Image.open("dog.jpg")

# test texts
texts = ["a dog", "a car", "a plane"]

print("PROCESSING")

inputs = processor(text=texts, images=image, return_tensors="pt", padding=True)

outputs = model(**inputs)
logits_per_image = outputs.logits_per_image

print("RESULT:")
print(logits_per_image.softmax(dim=1))