"""
Converts DINOv3 ViT-L/16 (the Hugging Face checkpoint that BLIP-3D conditions on) to a GGUF file for
tools.doji.blip-3d.

The query, key and value weights of each block become one linear layer (attn_qkv), so that a block runs one product for
them; the key bias, which DINOv3 does not have, is zero. The linear weights get --type (Q8_0 by default; the K-quants
also work). The patch embedding is F16, everything else F32. The final norm of the checkpoint and the mask token are
left out: TRELLIS.2's feature extractor, which BLIP-3D uses, replaces the norm with one without weights.

  .venv/Scripts/python tools/convert_dino.py --type Q8_0

writes .cache/gguf/dinov3_vitl16_q8_0.gguf. Downloads the checkpoint to .cache/weights/dinov3-vitl16 the first time.
The weights are under the DINOv3 License, which goes with every copy of them.
"""
import argparse
import json
import os
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import gguf_writer  # noqa: E402
import kquants  # noqa: E402

REPO = "camenduru/dinov3-vitl16-pretrain-lvd1689m"
REVISION = "3c276edd87d6f6e569ff0c4400e086807d0f3881"
ARCHITECTURE = "dinov3"


def read_f32(path):
    """The tensors of a float32 safetensors file."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        data = np.fromfile(f, dtype=np.float32)
    header.pop("__metadata__", None)
    out = {}
    for name, e in header.items():
        if e["dtype"] != "F32":
            raise SystemExit(f"{name}: expected F32, found {e['dtype']}")
        begin, end = (o // 4 for o in e["data_offsets"])
        out[name] = data[begin:end].reshape(e["shape"])
    return out


def rename(source, config):
    """The tensors of transformers' DINOv3ViTModel under the names that the package reads."""
    if config.get("use_gated_mlp") or not config.get("query_bias", True) or config.get("key_bias"):
        raise SystemExit("Expected the plain MLP, and biases for the query and value only.")
    source = {name.removeprefix("model."): a for name, a in source.items()}
    out = {
        # The class token, then the register tokens: the tokens before the patches.
        "v.prefix_embd": np.concatenate([source["embeddings.cls_token"][0], source["embeddings.register_tokens"][0]]),
        "v.patch_embd.weight": source["embeddings.patch_embeddings.weight"],
        "v.patch_embd.bias": source["embeddings.patch_embeddings.bias"],
    }
    for i in range(config["num_hidden_layers"]):
        s, t = f"layer.{i}.", f"v.blk.{i}."
        q_bias, v_bias = source[s + "attention.q_proj.bias"], source[s + "attention.v_proj.bias"]
        out[t + "attn_qkv.weight"] = np.concatenate([source[s + f"attention.{p}_proj.weight"] for p in "qkv"])
        out[t + "attn_qkv.bias"] = np.concatenate([q_bias, np.zeros_like(q_bias), v_bias])
        for kind in ("weight", "bias"):
            out[t + f"ln1.{kind}"] = source[s + f"norm1.{kind}"]
            out[t + f"ln2.{kind}"] = source[s + f"norm2.{kind}"]
            out[t + f"attn_out.{kind}"] = source[s + f"attention.o_proj.{kind}"]
            out[t + f"ffn_up.{kind}"] = source[s + f"mlp.up_proj.{kind}"]
            out[t + f"ffn_down.{kind}"] = source[s + f"mlp.down_proj.{kind}"]
        out[t + "ls1.weight"] = source[s + "layer_scale1.lambda1"]
        out[t + "ls2.weight"] = source[s + "layer_scale2.lambda1"]
    return out


def encode(name, array, qtype):
    if name == "v.patch_embd.weight" and qtype != "F32":
        return gguf_writer.Blocks(array.shape, gguf_writer.F16, array.astype(np.float16).tobytes())
    if qtype == "F32" or array.ndim != 2 or not name.startswith("v.blk."):
        return array
    if qtype == "Q8_0":
        return gguf_writer.Q8(array)
    return gguf_writer.Blocks(array.shape, gguf_writer.TYPES[qtype], kquants.quantize(array, qtype))


def metadata(name, config, revision="", url=""):
    return {
        "general.architecture": ARCHITECTURE,
        "general.name": name,
        "general.license": "other",
        "general.license.name": "dinov3-license",
        "general.source.url": url,
        "general.source.revision": revision,
        "dinov3.attention.head_count": config["num_attention_heads"],
        "dinov3.attention.layer_norm_epsilon": float(config["layer_norm_eps"]),
        "dinov3.rope.freq_base": float(config["rope_theta"]),
    }


def main():
    from huggingface_hub import hf_hub_download

    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--type", default="Q8_0", choices=["F32", "Q8_0", "Q6_K", "Q4_K"])
    args = parser.parse_args()
    folder = os.path.join(ROOT, ".cache", "weights", "dinov3-vitl16")
    config_path, path = (hf_hub_download(REPO, name, revision=REVISION, local_dir=folder)
                         for name in ("config.json", "model.safetensors"))
    with open(config_path) as f:
        config = json.load(f)
    tensors = rename(read_f32(path), config)
    out = {name: encode(name, a, args.type) for name, a in tensors.items()}
    gguf_writer.write_gguf(os.path.join(ROOT, ".cache", "gguf", f"dinov3_vitl16_{args.type.lower()}.gguf"),
                           metadata("DINOv3 ViT-L/16", config, REVISION, f"https://huggingface.co/{REPO}"), out)


if __name__ == "__main__":
    main()
