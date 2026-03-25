import torch

def compute_similarity(image_embeds, text_embeds):
    # normalize (important)
    image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
    text_embeds = text_embeds / text_embeds.norm(dim=-1, keepdim=True)

    # cosine similarity
    similarity = image_embeds @ text_embeds.T
    return similarity


def recall_at_k(similarity, k=1):
    # get rankings
    rankings = similarity.argsort(dim=1, descending=True)

    correct = 0
    for i in range(len(rankings)):
        if i in rankings[i][:k]:
            correct += 1

    return correct / len(rankings)