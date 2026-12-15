"""Reference outputs and quantization error of the real sparse structure tower.

Builds the upstream modules in float32 (TRELLIS.2 SparseStructureFlowModel, blip3d Connector and ViewCodes) and
fills them either with the fetched bfloat16 weights or with the values a GGUF file holds (decoded with gguf-py). For
fixed random records it computes the conditioning and one velocity at t = 0.7:

- ``--save``: writes them as fixtures to .cache/real/<tag>_*.txt for the EditMode tests (tag from the GGUF name).
- With a GGUF file, it also prints the error of its velocity against the bfloat16 weights.

Run: tools/.venv/Scripts/python tools/reference_tower.py [.cache/gguf/blip3d_ss_q4_k.gguf] [--save]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tiny_pipelines"))
import convert_tower  # noqa: E402
import make_tiny_ss  # noqa: E402
import upstream  # noqa: E402

OUT = os.path.join(ROOT, ".cache", "real")
TIMESTEP = 0.7


def build():
    cfg = upstream.blip3d("models.flows").arch_config("ss")["args"]
    cfg["dtype"] = "float32"
    flow = upstream.trellis2("models.sparse_structure_flow").SparseStructureFlowModel(**cfg).eval()
    connector = upstream.blip3d("cond.connector").Connector().eval()
    views = upstream.blip3d("cond.stamp").ViewCodes()
    return flow, connector, views


def gguf_values(path):
    out = {}
    for t in GGUFReader(path).tensors:
        shape = tuple(int(d) for d in reversed(t.shape.tolist()))
        out[t.name] = dequantize(t.data, t.tensor_type).astype(np.float32).reshape(shape)
    return out


def load(values):
    flow, connector, views = build()
    make_tiny_ss.load_values(flow, connector, views, values)
    views.table = torch.from_numpy(values["views.table"].copy())
    for m in (flow, connector, views):
        m.requires_grad_(False)
    connector.seg_code = connector.seg_code.float()
    connector.patch_code = connector.patch_code.float()
    return flow, connector, views


def run(values, recs, x):
    flow, connector, views = load(values)
    assemble = upstream.blip3d("cond.assemble")
    out = {}
    for name, record in recs.items():
        c, u = assemble.cond_uncond(connector, views, record, dtype=torch.float32, device="cpu")
        out[f"{name}_cond"], out[f"{name}_uncond"] = c, u
        started = time.time()
        with torch.no_grad():
            out[f"{name}_velocity"] = flow(x, torch.tensor([TIMESTEP * 1000.0]), c)
        print(f"  {name}: velocity in {time.time() - started:.0f} s")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("gguf", nargs="?")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(os.cpu_count())

    generator = torch.Generator().manual_seed(0)
    recs = {k: v for k, v in make_tiny_ss.records(generator, in_dim=2048, cond_dim=1024).items() if k != "multiview"}
    x = torch.randn(1, 8, 16, 16, 16, generator=generator)
    bf16, _ = convert_tower.read_bf16(os.path.join(ROOT, ".cache", "weights", "blip3d_ss_bf16.safetensors"))

    if args.gguf:
        tag = os.path.splitext(os.path.basename(args.gguf))[0]
        result = run(gguf_values(args.gguf), recs, x)
    else:
        tag, result = "blip3d_ss_bf16", None
    reference = run(bf16, recs, x) if not args.save or not args.gguf else None

    if args.save:
        os.makedirs(OUT, exist_ok=True)
        files = dict(result or reference)
        files["x"] = x
        for name, record in recs.items():
            for key, value in record.items():
                if torch.is_tensor(value):
                    files[f"{name}_{key}"] = value.float()
        for key, value in files.items():
            values = value.detach().float().numpy().reshape(-1)
            with open(os.path.join(OUT, f"{tag}_{key}.txt"), "w", newline="\n") as f:
                f.write(",".join(f"{v:.9g}" for v in values))
        print(f"  wrote {len(files)} files to {OUT}")
    if result is not None and reference is not None:
        for key in reference:
            a, b = result[key].numpy(), reference[key].numpy()
            rel = np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean())
            print(f"{tag} {key}: relative RMS error {rel:.4f}, largest difference {np.abs(a - b).max():.3e}")


if __name__ == "__main__":
    main()
