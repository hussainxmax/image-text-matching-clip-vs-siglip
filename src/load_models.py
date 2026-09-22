from transformers import CLIPProcessor, CLIPModel, AutoProcessor, AutoModel

from src.config import CLIP_MODEL_NAME, SIGLIP_MODEL_NAME


def load_clip():
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    return model, processor


def load_siglip():
    model = AutoModel.from_pretrained(SIGLIP_MODEL_NAME)
    processor = AutoProcessor.from_pretrained(SIGLIP_MODEL_NAME)
    return model, processor
