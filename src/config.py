import os
import sys

# Optional: if your machine is short on space on the default drive, point
# pip installs / the HuggingFace cache at another location by setting these
# environment variables before running main.py. Not needed otherwise.
_extra_pythonpath = os.environ.get("EXTRA_PYTHONPATH")
if _extra_pythonpath:
    sys.path.insert(0, _extra_pythonpath)

_hf_home = os.environ.get("HF_HOME")
if _hf_home:
    os.environ["HF_HOME"] = _hf_home
    os.environ["TRANSFORMERS_CACHE"] = _hf_home

CLIP_MODEL_NAME = os.environ.get("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
SIGLIP_MODEL_NAME = os.environ.get("SIGLIP_MODEL_NAME", "google/siglip-base-patch16-224")
