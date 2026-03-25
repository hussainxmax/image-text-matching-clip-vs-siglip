import time
from src.embed import encode_images, encode_texts
from src.metrics import compute_similarity, recall_at_k

def evaluate(model, processor, images, texts):
    start = time.time()

    image_emb = encode_images(model, processor, images)
    text_emb = encode_texts(model, processor, texts)

    sim = compute_similarity(image_emb, text_emb)

    end = time.time()

    r1 = recall_at_k(sim, 1)
    r5 = recall_at_k(sim, min(5, len(texts)))

    return {
        "R@1": r1,
        "R@5": r5,
        "time": end - start
    }