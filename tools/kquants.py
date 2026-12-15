"""K-quant encoders (Q2_K, Q3_K, Q4_K, Q6_K) in numpy.

gguf-py decodes these types but has no encoders. These are ports of the reference encoders of ggml
(``quantize_row_q*_K_ref`` in ggml/src/ggml-quants.c, without an importance matrix), vectorized over blocks. They
compute in float32 and round like ggml's ``nearest_int`` (half to even). Sums run in another order than in C, so a
block can differ from llama-quantize in rare ties; the format is the same.

``quantize(values, type)`` takes a float32 array whose last dimension is a multiple of 256 and returns the raw bytes
of the blocks, row after row, as a uint8 array of shape (rows, row bytes).
"""
import numpy as np

QK_K = 256
GROUP_MAX_EPS = np.float32(1e-15)
F32 = np.float32


def _rint(x):
    return np.rint(x).astype(np.int32)


def _f16(x):
    return np.asarray(x, dtype=F32).astype(np.float16)


def _make_qkx2_quants(x, w, nmax, rmin, rdelta, nstep, use_mad):
    """Scale and minimum of each row of x (asymmetric, levels 0..nmax), searched like ggml's make_qkx2_quants.
    Returns scale, the negated minimum, and the levels."""
    with np.errstate(divide="ignore", invalid="ignore"):
        mn = np.minimum(x.min(axis=1), F32(0))
        mx = x.max(axis=1)
        sum_w = w.sum(axis=1)
        sum_x = (w * x).sum(axis=1)
        flat = mx == mn
        rng = np.where(flat, F32(1), mx - mn)

        def error(scale, mins, levels):
            d = scale[:, None] * levels + mins[:, None] - x
            return (w * (np.abs(d) if use_mad else d * d)).sum(axis=1)

        iscale = F32(nmax) / rng
        scale = F32(1) / iscale
        levels = np.clip(_rint(iscale[:, None] * (x - mn[:, None])), 0, nmax).astype(F32)
        best = error(scale, mn, levels)
        if nstep >= 1:
            for step in range(nstep + 1):
                iscale = (F32(rmin) + F32(rdelta) * F32(step) + F32(nmax)) / rng
                aux = np.clip(_rint(iscale[:, None] * (x - mn[:, None])), 0, nmax).astype(F32)
                sum_l = (w * aux).sum(axis=1)
                sum_l2 = (w * aux * aux).sum(axis=1)
                sum_xl = (w * aux * x).sum(axis=1)
                det = sum_w * sum_l2 - sum_l * sum_l
                this_scale = (sum_w * sum_xl - sum_x * sum_l) / det
                this_min = (sum_l2 * sum_x - sum_l * sum_xl) / det
                positive = this_min > 0
                this_min = np.where(positive, F32(0), this_min)
                this_scale = np.where(positive, sum_xl / sum_l2, this_scale)
                current = error(this_scale, this_min, aux)
                better = (det > 0) & (current < best)
                levels = np.where(better[:, None], aux, levels)
                best = np.where(better, current, best)
                scale = np.where(better, this_scale, scale)
                mn = np.where(better, this_min, mn)
        levels = np.where(flat[:, None], F32(0), levels)
        scale = np.where(flat, F32(0), scale)
    return scale.astype(F32), (-mn).astype(F32), levels.astype(np.int32)


def _abs_argmax(x):
    """The value of largest magnitude of each row; the first one on ties, like ggml's strict comparison."""
    return np.take_along_axis(x, np.abs(x).argmax(axis=1)[:, None], axis=1)[:, 0]


def _make_qx_quants(x, nmax):
    """Symmetric scale of each row of x with weights x*x (ggml make_qx_quants, rmse_type 1). Levels are offset by
    nmax."""
    with np.errstate(divide="ignore", invalid="ignore"):
        peak = _abs_argmax(x)
        zero = np.abs(peak) < GROUP_MAX_EPS
        w = x * x

        def try_scale(iscale):
            l = np.clip(_rint(iscale[:, None] * x), -nmax, nmax - 1)
            lf = l.astype(F32)
            return l, (w * x * lf).sum(axis=1), (w * lf * lf).sum(axis=1)

        l, sumlx, suml2 = try_scale(F32(-nmax) / peak)
        levels = l + nmax
        scale = np.where(suml2 != 0, sumlx / suml2, F32(0))
        best = scale * sumlx
        for step in range(-9, 10):
            if step == 0:
                continue
            l, sumlx, suml2 = try_scale(-(F32(nmax) + F32(0.1) * F32(step)) / peak)
            better = (suml2 > 0) & (sumlx * sumlx > best * suml2)
            levels = np.where(better[:, None], l + nmax, levels)
            scale = np.where(better, sumlx / suml2, scale)
            best = np.where(better, scale * sumlx, best)
        levels = np.where(zero[:, None], 0, levels)
        scale = np.where(zero, F32(0), scale)
    return scale.astype(F32), levels


def _make_q3_quants(x, nmax):
    """Symmetric scale of each row of x, refined element by element (ggml make_q3_quants with do_rmse). Levels are
    offset by nmax."""
    with np.errstate(divide="ignore", invalid="ignore"):
        peak = _abs_argmax(x)
        zero = np.abs(peak) < GROUP_MAX_EPS
        iscale = F32(-nmax) / peak
        levels = np.clip(_rint(iscale[:, None] * x), -nmax, nmax - 1)
        w = x * x
        lf = levels.astype(F32)
        sumlx = (w * x * lf).sum(axis=1)
        suml2 = (w * lf * lf).sum(axis=1)
        active = ~zero
        for _ in range(5):
            changed = np.zeros(len(x), dtype=bool)
            for i in range(x.shape[1]):
                xi, wi, li = x[:, i], w[:, i], levels[:, i].astype(F32)
                slx = sumlx - wi * xi * li
                sl2 = suml2 - wi * li * li
                new_l = np.clip(_rint(xi * sl2 / slx), -nmax, nmax - 1)
                nf = new_l.astype(F32)
                slx2 = slx + wi * xi * nf
                sl22 = sl2 + wi * nf * nf
                take = (active & (slx > 0) & (new_l != levels[:, i]) & (sl22 > 0)
                        & (slx2 * slx2 * suml2 > sumlx * sumlx * sl22))
                levels[:, i] = np.where(take, new_l, levels[:, i])
                sumlx = np.where(take, slx2, sumlx)
                suml2 = np.where(take, sl22, suml2)
                changed |= take
            active &= changed
            if not active.any():
                break
        scale = np.where(suml2 > 0, sumlx / suml2, F32(0))
        levels = np.where(zero[:, None], 0, levels + nmax)
        scale = np.where(zero, F32(0), scale)
    return scale.astype(F32), levels


def _pack2(levels):
    """2-bit levels (blocks, 256) to (blocks, 64) bytes: four 32-value groups of each 128-value half share a byte."""
    q = levels.reshape(-1, 2, 4, 32).astype(np.uint8)
    return (q[:, :, 0] | (q[:, :, 1] << 2) | (q[:, :, 2] << 4) | (q[:, :, 3] << 6)).reshape(-1, 64)


def quantize_q4_k(x):
    nb = len(x)
    sub = x.reshape(nb * 8, 32)
    av = np.sqrt((sub * sub).sum(axis=1) / F32(32))
    scales, mins, levels = _make_qkx2_quants(sub, av[:, None] + np.abs(sub), 15, -1.0, 0.1, 20, False)
    scales, mins = scales.reshape(nb, 8), mins.reshape(nb, 8)
    max_scale = np.maximum(scales.max(axis=1), F32(0))
    max_min = np.maximum(mins.max(axis=1), F32(0))
    with np.errstate(divide="ignore"):
        inv_scale = np.where(max_scale > 0, F32(63) / max_scale, F32(0))
        inv_min = np.where(max_min > 0, F32(63) / max_min, F32(0))
    ls = np.minimum(63, _rint(inv_scale[:, None] * scales).astype(np.uint8))
    lm = np.minimum(63, _rint(inv_min[:, None] * mins).astype(np.uint8))
    packed = np.zeros((nb, 12), dtype=np.uint8)
    packed[:, 0:4] = ls[:, 0:4] | ((ls[:, 4:8] >> 4) << 6)
    packed[:, 4:8] = lm[:, 0:4] | ((lm[:, 4:8] >> 4) << 6)
    packed[:, 8:12] = (ls[:, 4:8] & 0xF) | ((lm[:, 4:8] & 0xF) << 4)
    d = _f16(max_scale / F32(63))
    dmin = _f16(max_min / F32(63))
    step = d.astype(F32)[:, None] * ls.astype(F32)
    offset = dmin.astype(F32)[:, None] * lm.astype(F32)
    xs = x.reshape(nb, 8, 32)
    with np.errstate(divide="ignore", invalid="ignore"):
        fresh = np.clip(_rint((xs + offset[:, :, None]) / step[:, :, None]), 0, 15)
    levels = np.where((step != 0)[:, :, None], fresh, levels.reshape(nb, 8, 32)).astype(np.uint8)
    pairs = levels.reshape(nb, 4, 2, 32)
    qs = (pairs[:, :, 0] | (pairs[:, :, 1] << 4)).reshape(nb, 128)
    return np.concatenate([d.view(np.uint8).reshape(nb, 2), dmin.view(np.uint8).reshape(nb, 2), packed, qs], axis=1)


def quantize_q6_k(x):
    nb = len(x)
    scales, levels = _make_qx_quants(x.reshape(nb * 16, 16), 32)
    scales = scales.reshape(nb, 16)
    peak = _abs_argmax(scales)
    zero = np.abs(peak) < GROUP_MAX_EPS
    with np.errstate(divide="ignore", invalid="ignore"):
        iscale = np.where(zero, F32(0), F32(-128) / peak)
        d = _f16(np.where(zero, F32(0), F32(1) / iscale))
    sc = np.minimum(127, _rint(iscale[:, None] * scales)).astype(np.int8)
    step = d.astype(F32)[:, None] * sc.astype(F32)
    xs = x.reshape(nb, 16, 16)
    with np.errstate(divide="ignore", invalid="ignore"):
        fresh = np.clip(_rint(xs / step[:, :, None]), -32, 31) + 32
    levels = np.where((step != 0)[:, :, None], fresh, levels.reshape(nb, 16, 16)).reshape(nb, 2, 4, 32).astype(np.uint8)
    lo = levels & 0xF
    ql = np.concatenate([lo[:, :, 0] | (lo[:, :, 2] << 4), lo[:, :, 1] | (lo[:, :, 3] << 4)], axis=2).reshape(nb, 128)
    hi = levels >> 4
    qh = (hi[:, :, 0] | (hi[:, :, 1] << 2) | (hi[:, :, 2] << 4) | (hi[:, :, 3] << 6)).reshape(nb, 64)
    out = np.concatenate([ql, qh, sc.view(np.uint8), d.view(np.uint8).reshape(nb, 2)], axis=1)
    out[zero] = 0
    return out


def quantize_q3_k(x):
    nb = len(x)
    scales, levels = _make_q3_quants(x.reshape(nb * 16, 16), 4)
    scales = scales.reshape(nb, 16)
    peak = _abs_argmax(scales)
    nonzero = peak != 0
    with np.errstate(divide="ignore", invalid="ignore"):
        iscale = np.where(nonzero, F32(-32) / peak, F32(0))
        d = _f16(np.where(nonzero, F32(1) / iscale, F32(0)))
    l = np.where(nonzero[:, None], np.clip(_rint(iscale[:, None] * scales), -32, 31) + 32, 0).astype(np.uint8)
    packed = np.zeros((nb, 12), dtype=np.uint8)
    packed[:, 0:8] = (l[:, 0:8] & 0xF) | ((l[:, 8:16] & 0xF) << 4)
    high = l >> 4
    for j in range(16):
        packed[:, 8 + j % 4] |= high[:, j] << (2 * (j // 4))
    step = d.astype(F32)[:, None] * (l.astype(F32) - F32(32))
    xs = x.reshape(nb, 16, 16)
    with np.errstate(divide="ignore", invalid="ignore"):
        fresh = np.clip(_rint(xs / step[:, :, None]), -4, 3) + 4
    levels = np.where((step != 0)[:, :, None], fresh, levels.reshape(nb, 16, 16)).reshape(nb, 256)
    high_bit = levels > 3
    levels = np.where(high_bit, levels - 4, levels)
    hmask = np.zeros((nb, 32), dtype=np.uint8)
    for bit in range(8):
        hmask |= high_bit[:, bit * 32:(bit + 1) * 32].astype(np.uint8) << bit
    return np.concatenate([hmask, _pack2(levels), packed, d.view(np.uint8).reshape(nb, 2)], axis=1)


def quantize_q2_k(x):
    nb = len(x)
    sub = x.reshape(nb * 16, 16)
    scales, mins, levels = _make_qkx2_quants(sub, np.abs(sub), 3, -0.5, 0.1, 15, True)
    scales, mins = scales.reshape(nb, 16), mins.reshape(nb, 16)
    max_scale = np.maximum(scales.max(axis=1), F32(0))
    max_min = np.maximum(mins.max(axis=1), F32(0))
    with np.errstate(divide="ignore", invalid="ignore"):
        ls = np.where((max_scale > 0)[:, None], _rint((F32(15) / max_scale)[:, None] * scales), 0).astype(np.uint8)
        lm = np.where((max_min > 0)[:, None], _rint((F32(15) / max_min)[:, None] * mins), 0).astype(np.uint8)
    packed = ls | (lm << 4)
    d = _f16(np.where(max_scale > 0, max_scale / F32(15), F32(0)))
    dmin = _f16(np.where(max_min > 0, max_min / F32(15), F32(0)))
    step = d.astype(F32)[:, None] * (packed & 0xF).astype(F32)
    offset = dmin.astype(F32)[:, None] * (packed >> 4).astype(F32)
    xs = x.reshape(nb, 16, 16)
    with np.errstate(divide="ignore", invalid="ignore"):
        fresh = np.clip(_rint((xs + offset[:, :, None]) / step[:, :, None]), 0, 3)
    levels = np.where((step != 0)[:, :, None], fresh, levels.reshape(nb, 16, 16)).reshape(nb, 256)
    return np.concatenate([packed, _pack2(levels), d.view(np.uint8).reshape(nb, 2), dmin.view(np.uint8).reshape(nb, 2)],
                          axis=1)


ENCODERS = {"Q2_K": quantize_q2_k, "Q3_K": quantize_q3_k, "Q4_K": quantize_q4_k, "Q6_K": quantize_q6_k}
BLOCK_BYTES = {"Q2_K": 84, "Q3_K": 110, "Q4_K": 144, "Q6_K": 210}


def quantize(values, qtype, chunk_blocks=1 << 15):
    """Raw blocks of ``values`` (float32, last dimension a multiple of 256) as uint8 (rows, row bytes)."""
    values = np.ascontiguousarray(values, dtype=F32)
    rows = values.reshape(-1, values.shape[-1])
    if rows.shape[1] % QK_K:
        raise ValueError(f"{qtype} needs rows of a multiple of {QK_K} values, not {rows.shape[1]}")
    blocks = rows.reshape(-1, QK_K)
    out = np.empty((len(blocks), BLOCK_BYTES[qtype]), dtype=np.uint8)
    encode = ENCODERS[qtype]
    for start in range(0, len(blocks), chunk_blocks):
        out[start:start + chunk_blocks] = encode(blocks[start:start + chunk_blocks])
    return out.reshape(len(rows), -1)
