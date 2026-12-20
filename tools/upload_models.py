"""Uploads the GGUF files that model-hub-manifest.json lists, their model card and their licenses to julienkay/BLIP-3D-gguf.

Everything goes into one commit. The script prints its id, which the manifest pins as the revision.

Run: HF_TOKEN_PATH=<token file> python tools/upload_models.py [--card] [--dry-run]
"""
import argparse
import hashlib
import json
import os
import sys

from huggingface_hub import CommitOperationAdd, HfApi
from huggingface_hub.errors import RepositoryNotFoundError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "julienkay/BLIP-3D-gguf"
GGUF = os.path.join(ROOT, ".cache", "gguf")
CARD = os.path.join(ROOT, "tools", "model_card", "README.md")
LICENSES = {
    "LICENSE-BLIP-3D.txt": os.path.join(ROOT, ".cache", "src", "BLIP-3D", "LICENSE.txt"),
    "LICENSE-TRELLIS.txt": os.path.join(ROOT, ".cache", "src", "TRELLIS.2", "LICENSE"),
    "LICENSE-DINOv3.md": os.path.join(ROOT, "tools", "model_card", "LICENSE-DINOv3.md"),
}
NETWORKS = {
    "blip3d_ss_q4_k.gguf": "Sparse structure flow",
    "trellis_ss_dec_f16.gguf": "Sparse structure decoder",
    "blip3d_shape_q8_0.gguf": "Shape flow, 512³",
    "trellis2_shape_dec_q8_0.gguf": "Shape decoder",
    "blip3d_tex_q4_k.gguf": "Texture flow, 512³",
    "trellis2_tex_dec_q8_0.gguf": "Texture decoder",
    "dinov3_vitl16_q8_0.gguf": "DINOv3 ViT-L/16, for pictures",
    "blip3d_shape_1024_q8_0.gguf": "Shape flow, 1024³",
    "blip3d_tex_1024_q4_k.gguf": "Texture flow, 1024³",
}


def manifest_files():
    """The (path, optional) of the files of this repository in the manifest of the package."""
    with open(os.path.join(ROOT, "tools.doji.blip-3d", "model-hub-manifest.json"), encoding="utf-8") as f:
        model = next(m for m in json.load(f)["models"] if m["id"] == REPO)
    return [(e["path"], e.get("optional", False)) for e in model["files"]]


def card(files):
    gib = {name: os.path.getsize(os.path.join(GGUF, name)) / 2**30 for name, _ in files}
    rows = "\n".join(f"| `{name}` | {NETWORKS[name]} | {gib[name]:.2f} GiB |" for name, _ in files)
    with open(CARD, encoding="utf-8") as f:
        text = f.read()
    return (text.replace("@FILES@", rows)
            .replace("@STANDARD@", f"{sum(gib[n] for n, optional in files if not optional):.1f}")
            .replace("@HIGH@", f"{sum(gib[n] for n, optional in files if optional):.1f}"))


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--card", action="store_true", help="upload only the model card")
    parser.add_argument("--dry-run", action="store_true", help="check the files and print the card")
    args = parser.parse_args()
    files = manifest_files()
    sources = {name: os.path.join(GGUF, name) for name, _ in files} | LICENSES
    missing = [p for p in sources.values() if not os.path.isfile(p)]
    if missing:
        sys.exit(f"Missing: {missing}")
    text = card(files)
    api = HfApi()
    try:
        info = api.model_info(REPO)
        print(f"{REPO} exists, private: {info.private}, files: {[s.rfilename for s in info.siblings]}")
    except RepositoryNotFoundError:
        print(f"{REPO} does not exist")
    if args.dry_run:
        sys.stdout.reconfigure(encoding="utf-8")
        print(text)
        return
    user = api.whoami()["name"]
    if user != REPO.split("/")[0]:
        sys.exit(f"Logged in as {user}, not as the owner of {REPO}")
    api.create_repo(REPO, repo_type="model", private=False, exist_ok=True)
    operations = [CommitOperationAdd("README.md", text.encode())]
    if args.card:
        print(f"Revision: {api.create_commit(REPO, operations, commit_message='Update the model card').oid}")
        return
    operations += [CommitOperationAdd(name, path) for name, path in sources.items()]
    commit = api.create_commit(REPO, operations, commit_message="Add the GGUF files, the model card and the licenses")
    remote = {s.rfilename: s for s in api.model_info(REPO, revision=commit.oid, files_metadata=True).siblings}
    for name, _ in files:
        if remote[name].lfs.sha256 != sha256(sources[name]):
            sys.exit(f"{name}: the uploaded file differs")
    print(f"The {len(files)} uploaded files match. Revision: {commit.oid}")


if __name__ == "__main__":
    main()
