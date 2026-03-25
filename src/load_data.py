from transformers import AutoProcessor, AutoModel

def load_siglip():
    model = AutoModel.from_pretrained("google/siglip-base-patch16-224")
    processor = AutoProcessor.from_pretrained("google/siglip-base-patch16-224")
    return model, processor