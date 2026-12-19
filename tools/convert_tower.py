"""Converts a fetched BLIP-3D tower (tools/fetch_tower.py) to one GGUF file for the package.

Quantization:
- The linear weights of the flow blocks: --type. The default is Q8_0 for the shape towers, whose result moves far
  with Q4_K, and Q4_K for the others. Q6_K, Q3_K and Q2_K also work.
- The other linear weights (timestep MLP, shared adaLN, connector): Q8_0. They run once per step or once per
  generation and are small, so a higher precision costs little.
- The input and output layers of the flow, norms, biases, the per-block modulation, RoPE norm gains and the code
  tables: F32.

Run: tools/.venv/Scripts/python tools/convert_tower.py ss --type Q4_K
writes .cache/gguf/blip3d_ss_q4_k.gguf.
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also under python -I

import gguf_writer
import kquants

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESOLUTION = {"ss": 16, "shape": 32, "tex": 32, "shape_1024": 64, "tex_1024": 64}
FULL_PRECISION = ("flow.input_layer.weight", "flow.out_layer.weight")


def read_bf16(path):
    """The bfloat16 and float32 tensors of a safetensors file as float32 arrays, and its metadata."""
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
        data = np.fromfile(f, dtype=np.uint8)
    metadata = header.pop("__metadata__", {})
    out = {}
    for name, e in header.items():
        begin, end = e["data_offsets"]
        values = data[begin:end].tobytes()
        if e["dtype"] == "F32":
            array = np.frombuffer(values, np.float32)
        else:
            array = (np.frombuffer(values, np.uint16).astype(np.uint32) << 16).view(np.float32)
        out[name] = array.reshape(e["shape"])
    return out, metadata


def type_of(name, array, block_type):
    if array.ndim != 2 or not name.endswith(".weight") or name in FULL_PRECISION:
        return "F32"
    chosen = block_type if name.startswith("flow.blocks.") else "Q8_0"
    if chosen != "Q8_0" and array.shape[1] % kquants.QK_K:
        chosen = "Q8_0"
    if array.shape[1] % 32:
        return "F32"
    return chosen


def encode(array, qtype):
    if qtype == "F32":
        return array
    if qtype == "Q8_0":
        return gguf_writer.Q8(array)
    return gguf_writer.Blocks(array.shape, gguf_writer.TYPES[qtype], kquants.quantize(array, qtype))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tower", choices=sorted(RESOLUTION))
    parser.add_argument("--type", choices=["Q8_0", "Q6_K", "Q4_K", "Q3_K", "Q2_K"],
                        help="default: Q8_0 for the shape towers, Q4_K for the others")
    args = parser.parse_args()
    kind = args.tower.removesuffix("_1024")
    args.type = args.type or ("Q8_0" if kind == "shape" else "Q4_K")
    source = os.path.join(ROOT, ".cache", "weights", f"blip3d_{args.tower}_bf16.safetensors")
    tensors, source_meta = read_bf16(source)
    out_dir = os.path.join(ROOT, ".cache", "gguf")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"blip3d_{args.tower}_{args.type.lower()}.gguf")

    counts, out, started = {}, {}, time.time()
    for name in sorted(tensors):
        qtype = type_of(name, tensors[name], args.type)
        counts[qtype] = counts.get(qtype, 0) + tensors[name].size
        out[name] = encode(tensors[name], qtype)
    print("  " + ", ".join(f"{t}: {n / 1e6:.1f}M values" for t, n in sorted(counts.items()))
          + f" ({time.time() - started:.0f} s)")
    metadata = {
        "general.architecture": "blip3d",
        "general.name": f"BLIP-3D {args.tower} tower",
        "general.license": "cc-by-nc-4.0",
        "general.source.url": f"https://huggingface.co/{source_meta.get('repo', '')}",
        "general.source.revision": source_meta.get("revision", ""),
        "general.quantization": args.type,
        "blip3d.tower": kind,
        "blip3d.resolution": RESOLUTION[args.tower],
    }
    gguf_writer.write_gguf(out_path, metadata, out)


if __name__ == "__main__":
    main()
