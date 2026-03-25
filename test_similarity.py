import sys
sys.path.insert(0, "D:\\python_packages")

from PIL import Image
from src.load_models import load_clip
from src.embed import encode_images, encode_texts
from src.metrics import compute_similarity, recall_at_k

print("Loading model...")
model, processor = load_clip()

image = Image.open("dog.jpg")
texts = ["a dog", "a car", "a plane"]

print("Encoding...")
image_emb = encode_images(model, processor, [image])
text_emb = encode_texts(model, processor, texts)

print("Computing similarity...")
sim = compute_similarity(image_emb, text_emb)

print("Similarity matrix:")
print(sim)

r1 = recall_at_k(sim, k=1)
print("Recall@1:", r1)