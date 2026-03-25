import sys
sys.path.insert(0, "D:\\python_packages")

from src.load_models import load_clip
from src.embed import encode_images, encode_texts
from src.metrics import compute_similarity, recall_at_k
from data.test_data import load_test_data

print("Loading model...")
model, processor = load_clip()

data = load_test_data()

images = [item["image"] for item in data]
texts = [item["caption"] for item in data]

print("Encoding...")
image_emb = encode_images(model, processor, images)
text_emb = encode_texts(model, processor, texts)

print("Computing similarity...")
sim = compute_similarity(image_emb, text_emb)

print("Similarity matrix:")
print(sim)

print("Recall@1:", recall_at_k(sim, 1))
print("Recall@3:", recall_at_k(sim, 3))