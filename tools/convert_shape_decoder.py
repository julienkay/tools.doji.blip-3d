"""
Converts TRELLIS.2's shape decoder (shape_dec_next_dc_f16c32_fp16 of microsoft/TRELLIS.2-4B, which BLIP-3D uses to turn
its shape latent into a mesh) to a GGUF file for tools.doji.blip-3d.

The checkpoint is float16 and stays float16. The file also holds the normalization of the shape latent of the TRELLIS.2
shape flow (latent_mean, latent_std, from configs/gen/slat_flow_img2shape_dit_1_3B_512_bf16.json of the TRELLIS.2 repo),
which the decoder undoes on its input. The file goes to .cache/gguf/trellis2_shape_dec_f16.gguf.

  .venv/Scripts/python tools/convert_shape_decoder.py

Downloads the checkpoint with huggingface_hub to .cache/weights/trellis2-4b the first time.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gguf_writer  # noqa: E402
import upstream  # noqa: E402
from convert_ss_decoder import read_safetensors, to_gguf  # noqa: E402

REPO = "microsoft/TRELLIS.2-4B"
REVISION = "af44b45f2e35a493886929c6d786e563ec68364d"
NAME = "ckpts/shape_dec_next_dc_f16c32_fp16"
ARCHITECTURE = "trellis2_shape_dec"
FLOW_CONFIG = "slat_flow_img2shape_dit_1_3B_512_bf16"


def latent_stats():
    """The (mean, std) of the shape latent, as blip3d's latent_stats reads them."""
    with open(os.path.join(upstream.TRELLIS2, "configs", "gen", FLOW_CONFIG + ".json")) as f:
        n = json.load(f)["dataset"]["args"]["normalization"]
    return np.asarray(n["mean"], np.float32), np.asarray(n["std"], np.float32)


def main():
    from huggingface_hub import hf_hub_download

    folder = os.path.join(ROOT, ".cache", "weights", "trellis2-4b")
    paths = [hf_hub_download(REPO, NAME + ext, revision=REVISION, local_dir=folder) for ext in (".json", ".safetensors")]
    with open(paths[0]) as f:
        config = json.load(f)
    if config["name"] != "FlexiDualGridVaeDecoder":
        raise SystemExit(f"Expected a FlexiDualGridVaeDecoder, the config has {config['name']}.")
    args = config["args"]
    if set(args["block_type"]) != {"SparseConvNeXtBlock3d"} or set(args["up_block_type"]) != {"SparseResBlockC2S3d"}:
        raise SystemExit("Expected ConvNeXt blocks and channel-to-spatial upsampling.")
    tensors = to_gguf(read_safetensors(paths[1]))
    mean, std = latent_stats()
    tensors["latent_mean"] = mean
    tensors["latent_std"] = std
    # BLIP-3D decodes its 32³ latent at 512³ (blip3d's Latents.resolution).
    latent_resolution = 32
    resolution = latent_resolution * 2 ** (len(args["num_blocks"]) - 1)
    metadata = {
        "general.architecture": ARCHITECTURE,
        "general.name": "TRELLIS.2 shape decoder",
        "general.license": "mit",
        "general.source.url": f"https://huggingface.co/{REPO}",
        "general.source.revision": REVISION,
        ARCHITECTURE + ".resolution": resolution,
        ARCHITECTURE + ".voxel_margin": float(args.get("voxel_margin", 0.5)),
    }
    out_dir = os.path.join(ROOT, ".cache", "gguf")
    os.makedirs(out_dir, exist_ok=True)
    gguf_writer.write_gguf(os.path.join(out_dir, "trellis2_shape_dec_f16.gguf"), metadata,
                           {k: tensors[k] for k in sorted(tensors)})


if __name__ == "__main__":
    main()
