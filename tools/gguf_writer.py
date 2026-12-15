"""GGUF files of version 3 with F32 and block-quantized tensors (Q8_0 here, K-quants from kquants.py), written with
numpy only.

Tensors keep their torch shape and names. GGUF lists the dimensions innermost first, so a linear weight of torch
shape (out, in) is (in, out) in the file, as llama.cpp and gguf-py write it.
"""
import os
import struct

import numpy as np

ALIGNMENT = 32
F32, F16, Q8_0 = 0, 1, 8
TYPES = {"Q8_0": 8, "Q2_K": 10, "Q3_K": 11, "Q4_K": 12, "Q6_K": 14}


class Blocks:
    """A tensor of raw quantized blocks: its torch shape, its GGML type id and its bytes."""

    def __init__(self, shape, kind, raw):
        self.shape, self.kind, self.raw = tuple(shape), kind, raw


class Q8(Blocks):
    """A tensor in Q8_0 blocks, as ggml's quantize_row_q8_0_ref writes them: per 32 values a float16 scale
    d = max|x| / 127, then the 32 values round(x / d) as int8."""

    def __init__(self, array):
        array = np.asarray(array, dtype=np.float32)
        self.shape, self.kind = array.shape, Q8_0
        blocks = array.reshape(-1, 32)
        d = np.abs(blocks).max(axis=1, keepdims=True) / 127
        inverse = np.divide(1, d, out=np.zeros_like(d), where=d != 0)
        scaled = blocks * inverse
        q = (np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)).astype(np.int8)  # roundf: halves away from zero
        d16 = d.astype(np.float16)
        self.raw = b"".join(s.tobytes() + v.tobytes() for s, v in zip(d16, q))
        # The values that the file holds, which the reference outputs use.
        self.dequantized = (d16.astype(np.float32) * q).reshape(self.shape)


def quantize_q8_0(tensors, keep_f32=()):
    """Q8_0 for the linear weights (2-D, named .weight) whose rows are a multiple of 32 values, F32 for the rest, as llama.cpp keeps tensors
    that do not fit the blocks. Names in ``keep_f32`` stay F32. Returns the tensors of the file and the values they
    hold."""
    out = {}
    for name, a in tensors.items():
        fits = a.ndim == 2 and name.endswith(".weight") and a.shape[1] % 32 == 0 and name not in keep_f32
        out[name] = Q8(a) if fits else a
    values = {name: t.dequantized if isinstance(t, Q8) else t for name, t in out.items()}
    print(f"  {sum(isinstance(t, Q8) for t in out.values())} of {len(out)} tensors in Q8_0")
    return out, values


def _string(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _value(v):
    if isinstance(v, bool):
        return struct.pack("<IB", 7, int(v))
    if isinstance(v, str):
        return struct.pack("<I", 8) + _string(v)
    if isinstance(v, float):
        return struct.pack("<If", 6, v)
    if isinstance(v, (list, tuple)):  # an array of int32
        return struct.pack("<IIQ", 9, 5, len(v)) + b"".join(struct.pack("<i", i) for i in v)
    return struct.pack("<II", 4, v)  # uint32, as llama.cpp writes counts


def write_gguf(path, metadata, tensors):
    """Writes ``tensors`` (names to float arrays in torch shape, or Blocks) with ``metadata`` (str, float, bool, int
    as uint32, or a list of int32)."""
    header = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(metadata))
    for key, v in metadata.items():
        header += _string(key) + _value(v)
    chunks, offset = [], 0
    for name, tensor in tensors.items():
        if isinstance(tensor, Blocks):
            shape, kind, raw = tensor.shape, tensor.kind, tensor.raw
        else:
            array = np.ascontiguousarray(tensor, dtype=np.float32)
            shape, kind, raw = array.shape, F32, array.tobytes()
        if len(shape) == 0:
            shape = (1,)
        header += _string(name) + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", d) for d in reversed(shape))
        header += struct.pack("<IQ", kind, offset)
        raw = memoryview(raw).cast("B") if not isinstance(raw, bytes) else raw
        padding = (-len(raw)) % ALIGNMENT
        chunks.append((raw, padding))
        offset += len(raw) + padding
    header += b"\0" * ((-len(header)) % ALIGNMENT)
    with open(path, "wb") as f:
        f.write(header)
        for raw, padding in chunks:
            f.write(raw)
            f.write(b"\0" * padding)
    print(f"  wrote {os.path.basename(path)} ({len(header) + offset} bytes)")
