import sys
sys.path.insert(0, "D:\\python_packages")

import torch


def encode_images(model, processor, images):
    inputs = processor(images=images, return_tensors="pt")

    with torch.no_grad():
        outputs = model.vision_model(pixel_values=inputs["pixel_values"])
        image_embeds = outputs.pooler_output

        # CLIP has projection layer
        if hasattr(model, "visual_projection"):
            image_embeds = model.visual_projection(image_embeds)

    return image_embeds


def encode_texts(model, processor, texts):
    inputs = processor(text=texts, return_tensors="pt", padding=True)

    with torch.no_grad():
        # CLIP usually has attention_mask, SigLIP may not
        text_kwargs = {
            "input_ids": inputs["input_ids"]
        }

        if "attention_mask" in inputs:
            text_kwargs["attention_mask"] = inputs["attention_mask"]

        outputs = model.text_model(**text_kwargs)
        text_embeds = outputs.pooler_output

        # CLIP has projection layer
        if hasattr(model, "text_projection"):
            text_embeds = model.text_projection(text_embeds)

    return text_embeds