"""Uploads the tiny random test models of .cache/tiny and their model card to doji-tech/tiny-blip3d-ss-gguf.

Run: HF_TOKEN_PATH=<token file> tools/.venv/Scripts/python tools/upload_tiny.py
"""
import os

from huggingface_hub import HfApi

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "doji-tech/tiny-blip3d-ss-gguf"
FILES = ["tiny_blip3d_ss.gguf", "tiny_blip3d_ss_q8_0.gguf", "tiny_trellis_ss_dec.gguf", "tiny_blip3d_shape.gguf",
         "tiny_trellis2_shape_dec.gguf", "tiny_trellis2_shape_dec_f16.gguf",
         "tiny_blip3d_tex.gguf", "tiny_trellis2_tex_dec_f16.gguf",
         "tiny_dinov3.gguf", "tiny_qwen3vl.gguf", "tiny_mmproj_qwen3vl.gguf"]

api = HfApi()
api.create_repo(REPO, repo_type="model", exist_ok=True)
api.upload_file(path_or_fileobj=os.path.join(ROOT, "tools", "tiny_pipelines", "README_tiny_blip3d_ss.md"),
                path_in_repo="README.md", repo_id=REPO, commit_message="Model card")
for name in FILES:
    api.upload_file(path_or_fileobj=os.path.join(ROOT, ".cache", "tiny", name), path_in_repo=name, repo_id=REPO,
                    commit_message=f"Add {name}")
print([s.rfilename for s in api.model_info(REPO).siblings])
