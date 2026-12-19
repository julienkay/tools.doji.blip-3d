"""Fetches the tensors of one BLIP-3D tower from the Hugging Face checkpoint with HTTP range requests.

A tower is the conditioning connector, the view codes and one flow. The script reads the safetensors header, maps the
v12 names to Blip3DTower names (blip3d.train.ckpt.from_v12), and reads only the tensors that inference needs. The
training-only projector, the step counter, the complex RoPE table and the other towers' tensors stay on the server.
The 1024 checkpoints already have the Blip3DTower names and keep a few tensors in float32.
It writes the tensors in their own type to .cache/weights/blip3d_<tower>_bf16.safetensors.

Run: tools/.venv/Scripts/python tools/fetch_tower.py ss
"""
import argparse
import json
import os
import struct
import sys
import time

from huggingface_hub import hf_hub_url

from huggingface_hub.utils import build_hf_headers, get_session

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # also under python -I

import upstream

REPO = "weikaih/BLIP-3D"
REVISION = "c91f200ef4623486a25b8c7d0863e6f6802bb234"
# The towers of the 1024 cascade end in _1024.
FILES = {t: f"{t}_ema/model.safetensors" for t in ("ss", "shape", "tex", "shape_1024", "tex_1024")}
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS = os.path.join(ROOT, ".cache", "weights")
CHUNK = 64 << 20  # Neighbouring tensors are read in one request up to this size.


def read_range(url, start, end, attempts=5):
    """Bytes [start, end) of the file at url. A dropped connection or a short read is retried, after a pause that
    doubles each time."""
    headers = build_hf_headers()
    headers["Range"] = f"bytes={start}-{end - 1}"
    for attempt in range(attempts):
        try:
            response = get_session().get(url, headers=headers, follow_redirects=True, timeout=120)
            response.raise_for_status()
            if len(response.content) != end - start:
                raise IOError(f"range {start}-{end} returned {len(response.content)} bytes")
            return response.content
        except Exception as e:  # httpx errors, short reads
            if attempt == attempts - 1:
                raise
            print(f"\n  retrying range {start}-{end} after: {e}")
            time.sleep(2 ** attempt)


def header(url):
    size = struct.unpack("<Q", read_range(url, 0, 8))[0]
    return 8 + size, json.loads(read_range(url, 8, 8 + size))


def wanted(names, tower):
    """Source names to Blip3DTower names, for the tensors inference needs."""
    ckpt = upstream.blip3d("train.ckpt")
    mapped = {n: n for n in names}
    if ckpt.is_v12(mapped):
        mapped = ckpt.from_v12(mapped, tower)
    return {source: target for target, source in mapped.items()
            if not target.startswith("road.") and not target.endswith("rope_phases")}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("tower", choices=sorted(FILES))
    args = parser.parse_args()
    url = hf_hub_url(REPO, FILES[args.tower], revision=REVISION)
    data_start, entries = header(url)
    entries.pop("__metadata__", None)
    names = wanted(entries, args.tower.removesuffix("_1024"))
    for source in names:
        if entries[source]["dtype"] not in ("BF16", "F32"):
            sys.exit(f"{source}: expected BF16 or F32, found {entries[source]['dtype']}")

    # Requests over runs of neighbouring tensors.
    order = sorted(names, key=lambda n: entries[n]["data_offsets"][0])
    runs, run = [], []
    for name in order:
        begin, end = entries[name]["data_offsets"]
        if run and (begin != entries[run[-1]]["data_offsets"][1] or end - entries[run[0]]["data_offsets"][0] > CHUNK):
            runs.append(run)
            run = []
        run.append(name)
    runs.append(run)

    total = sum(entries[n]["data_offsets"][1] - entries[n]["data_offsets"][0] for n in names)
    print(f"{len(names)} of {len(entries)} tensors, {total / 1e9:.2f} GB in {len(runs)} requests")
    os.makedirs(WEIGHTS, exist_ok=True)
    out_path = os.path.join(WEIGHTS, f"blip3d_{args.tower}_bf16.safetensors")
    targets = sorted(names.values())
    source_of = {t: s for s, t in names.items()}
    out_header, offset = {"__metadata__": {"repo": REPO, "revision": REVISION, "file": FILES[args.tower]}}, 0
    for target in targets:
        e = entries[source_of[target]]
        length = e["data_offsets"][1] - e["data_offsets"][0]
        out_header[target] = {"dtype": e["dtype"], "shape": e["shape"], "data_offsets": [offset, offset + length]}
        offset += length
    blob = json.dumps(out_header, separators=(",", ":")).encode()
    blob += b" " * ((-len(blob)) % 8)

    fetched = {}
    done = 0
    for run in runs:
        start = entries[run[0]]["data_offsets"][0]
        content = read_range(url, data_start + start, data_start + entries[run[-1]]["data_offsets"][1])
        for name in run:
            begin, end = entries[name]["data_offsets"]
            fetched[names[name]] = content[begin - start:end - start]
        done += len(content)
        print(f"\r  {done / 1e9:.2f} of {total / 1e9:.2f} GB", end="", flush=True)
    print()
    tmp = out_path + ".part"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(blob)))
        f.write(blob)
        for target in targets:
            f.write(fetched[target])
    os.replace(tmp, out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
