# CLIP vs SigLIP: Image-Text Matching Comparison

A small benchmark comparing OpenAI's [CLIP](https://huggingface.co/openai/clip-vit-base-patch32) and Google's [SigLIP](https://huggingface.co/google/siglip-base-patch16-224) on image-text retrieval: given a set of images and captions, how well does each model match the right caption to the right image?

## How it works

1. A set of image/caption pairs is loaded (`data/test_data.py`).
2. Each model encodes the images and the captions into embeddings (`src/embed.py`), correctly handling the differences between the two model families (CLIP exposes separate projection layers; SigLIP's text encoder doesn't use an attention mask the same way).
3. Cosine similarity is computed between every image and every caption, and Recall@1 / Recall@5 are computed from the similarity matrix (`src/metrics.py`): for each image, is the correct caption the top match (R@1), or in the top 5 (R@5)?
4. Results and a comparison chart are saved to `results/`.

## Setup

```bash
pip install -r requirements.txt
python main.py
```

If your machine is short on disk space on its default drive, you can point package installs and the HuggingFace model cache elsewhere instead of installing into the default location:

```bash
# Windows example
set EXTRA_PYTHONPATH=D:\python_packages
set HF_HOME=D:\hf_cache
python main.py
```

Neither variable is required — leave them unset for a normal install on any machine.

## Results

| Model | R@1 | R@5 | Time (s) |
|---|---|---|---|
| CLIP (`clip-vit-base-patch32`) | 0.917 | 1.000 | 10.69 |
| SigLIP (`siglip-base-patch16-224`) | 0.333 | 0.667 | 26.96 |

See `results/figures/comparison.png` for the chart and `results/tables/comparison.json` for the raw numbers.

*(n = 12 hand-picked image/caption pairs — a quick sanity-check comparison, not a full benchmark on a standard dataset like COCO or Flickr30k, so treat these numbers as directional rather than definitive.)*

**Why CLIP outscored SigLIP here:** this isn't necessarily "CLIP is the better model" in general — on standard large-scale benchmarks SigLIP is usually competitive with or ahead of CLIP. Two things likely explain the gap on this small set:
- Recall@K on raw cosine similarity is exactly how CLIP was trained to be evaluated (softmax-normalized contrastive loss across a batch). SigLIP is trained with a pairwise sigmoid loss instead, which optimizes each image-text pair independently rather than for batch-wide ranking — so plain cosine-similarity ranking isn't the metric SigLIP's embedding space was directly shaped for.
- n=12 is a very small sample; a handful of ranking mistakes swing the percentage a lot at that scale.

A fairer head-to-head would use a larger, standard retrieval set (COCO or Flickr30k captions) — worth flagging as a next step rather than treating this result as the final word.

## Project structure

```
main.py              entry point: runs both models and saves results
data/
  test_data.py        the image/caption pairs used for evaluation
  test_images/         sample images
src/
  config.py            model names + optional env-based path setup
  load_models.py        loads CLIP and SigLIP from HuggingFace
  embed.py              encodes images/text into embeddings for each model
  metrics.py             cosine similarity + Recall@K
  evaluate.py            runs one model end-to-end and times it
results/               generated output (tables + chart)
```
