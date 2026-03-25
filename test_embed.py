import sys
sys.path.insert(0, "D:\\python_packages")

from PIL import Image
from src.load_models import load_clip
from src.embed import encode_images, encode_texts

print("Loading model...")
model, processor = load_clip()

image = Image.open("dog.jpg")
texts = ["a dog", "a car", "a plane"]

print("Encoding...")

image_emb = encode_images(model, processor, [image])
text_emb = encode_texts(model, processor, texts)

print(type(image_emb))
print(type(text_emb))

print("Image embedding shape:", image_emb.size())
print("Text embedding shape:", text_emb.size())