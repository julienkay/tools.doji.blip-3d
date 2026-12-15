"""
Converts TRELLIS's sparse structure decoder (ss_dec_conv3d_16l8_fp16 of microsoft/TRELLIS-image-large, which BLIP-3D
uses to turn its sparse structure latent into a 64³ occupancy) to a GGUF file for tools.doji.blip-3d.

The float16 tensors (the convolutions of the blocks) stay float16; the float32 ones (input layer, norms, output layer)
stay float32. The file goes to .cache/gguf/trellis_ss_dec_f16.gguf.

  .venv/Scripts/python tools/convert_ss_decoder.py

Downloads the checkpoint with huggingface_hub to .cache/weights/trellis-image-large the first time.
"""
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gguf_writer  # noqa: E402

REPO = "microsoft/TRELLIS-image-large"
REVISION = "25e0d31ffbebe4b5a97464dd851910efc3002d96"
NAME = "ckpts/ss_dec_conv3d_16l8_fp16"
ARCHITECTURE = "trellis_ss_dec"


def read_safetensors(path):
    """The tensors of a safetensors file of float16 and float32 tensors, as numpy arrays of their dtype."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        data = f.read()
    header.pop("__metadata__", None)
    dtypes = {"F16": np.float16, "F32": np.float32}
    out = {}
    for name, info in header.items():
        begin, end = info["data_offsets"]
        out[name] = np.frombuffer(data[begin:end], dtype=dtypes[info["dtype"]]).reshape(info["shape"])
    return out


def to_gguf(tensors):
    """float16 arrays as F16 tensors, float32 arrays as F32."""
    out = {}
    for name in sorted(tensors):
        array = tensors[name]
        if array.dtype == np.float16:
            out[name] = gguf_writer.Blocks(array.shape, gguf_writer.F16, np.ascontiguousarray(array).tobytes())
        else:
            out[name] = array.astype(np.float32)
    return out


def metadata(name, license_id, url, revision):
    """The config (channels, blocks) comes from the tensor names and shapes, so the file stores none."""
    return {
        "general.architecture": ARCHITECTURE,
        "general.name": name,
        "general.license": license_id,
        "general.source.url": url,
        "general.source.revision": revision,
    }


def main():
    from huggingface_hub import hf_hub_download

    folder = os.path.join(ROOT, ".cache", "weights", "trellis-image-large")
    paths = [hf_hub_download(REPO, NAME + ext, revision=REVISION, local_dir=folder) for ext in (".json", ".safetensors")]
    with open(paths[0]) as f:
        config = json.load(f)["args"]
    if config.get("norm_type", "layer") != "layer":
        raise SystemExit(f"Expected the channel LayerNorm, the config has {config['norm_type']}.")
    tensors = read_safetensors(paths[1])
    out_dir = os.path.join(ROOT, ".cache", "gguf")
    os.makedirs(out_dir, exist_ok=True)
    gguf_writer.write_gguf(os.path.join(out_dir, "trellis_ss_dec_f16.gguf"),
                           metadata("TRELLIS sparse structure decoder", "mit",
                                    f"https://huggingface.co/{REPO}", REVISION),
                           to_gguf(tensors))


if __name__ == "__main__":
    main()
