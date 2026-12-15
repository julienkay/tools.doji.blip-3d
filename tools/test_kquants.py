"""Checks tools/kquants.py: gguf-py decodes the blocks, and the error falls in the expected order of the types.

Run: tools/.venv/Scripts/python tools/test_kquants.py
"""
import numpy as np
from gguf import GGMLQuantizationType as T
from gguf.quants import dequantize, quantize as gguf_quantize

import kquants

rng = np.random.default_rng(0)
rows = [
    rng.standard_normal((64, 1024)).astype(np.float32) * 0.02,  # weight-like
    (rng.standard_t(3, (64, 1024)) * 0.02).astype(np.float32),  # heavy tails
    np.abs(rng.standard_normal((8, 512))).astype(np.float32),  # all positive
    -np.abs(rng.standard_normal((8, 512))).astype(np.float32),  # all negative
    np.zeros((2, 256), np.float32),  # zero blocks
    np.full((2, 256), 0.5, np.float32),  # constant blocks
]
x = np.concatenate([r.reshape(-1, 256) for r in rows])
expected_order = ["Q8_0", "Q6_K", "Q5_0", "Q4_K", "Q4_0", "Q3_K", "Q2_K"]
errors = {}
for name in expected_order:
    qtype = T[name]
    if name in kquants.ENCODERS:
        raw = kquants.quantize(x, name)
    else:
        raw = gguf_quantize(x, qtype)
    y = dequantize(raw, qtype).reshape(x.shape)
    assert np.isfinite(y).all(), name
    assert np.abs(y[-4:-2]).max() == 0, f"{name}: zero blocks"
    # Relative RMS error of the Gaussian rows, which are like weights.
    g, gy = x[:256], y[:256]
    rel = float(np.sqrt(((gy - g) ** 2).mean() / (g ** 2).mean()))
    errors[name] = rel
    print(f"{name}: relative RMS error {rel:.4f}, {raw.nbytes * 8 / x.size:.4f} bits per value")
# Q4_K and Q5_0 are close; only the others have a fixed order.
order = [errors[n] for n in ["Q8_0", "Q6_K", "Q4_K", "Q4_0", "Q3_K", "Q2_K"]]
assert order == sorted(order) and errors["Q5_0"] < errors["Q4_0"], f"error order {errors}"
assert errors["Q4_K"] < 0.11 and errors["Q6_K"] < 0.03 and errors["Q3_K"] < 0.22 and errors["Q2_K"] < 0.40, errors
print("ok")
