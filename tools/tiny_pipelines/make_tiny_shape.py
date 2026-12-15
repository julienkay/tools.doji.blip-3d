"""
A tiny GGUF file and reference data for the shape tests of tools.doji.blip-3d (TinyShapeTest.cs).

  tiny_blip3d_shape.gguf   a tiny random BLIP-3D shape tower: the TRELLIS.2 SLatFlowModel (flow.*), the xf2 connector
                           (connector.*) and the view codes (views.table), with the names of blip3d's Blip3DTower

The references come from the upstream code (tools/upstream.py): blip3d's cond_uncond for the conditioning of a text and
a single-image record, the flow for one velocity on a set of voxels, and blip3d's sample_shape loop for a few steps with
guidance and rescale. The sparse attention of TRELLIS.2 needs xformers or flash_attn, which have no CPU build: a stand-in
for xformers' memory_efficient_attention with a block-diagonal mask computes the same softmax attention with torch.
The file goes to <out> (default .cache/tiny), the reference data to Tests/Editor/Resources.

  .venv/Scripts/python tiny_pipelines/make_tiny_shape.py [out]
"""
import math
import os
import sys
import types

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiny_ss as ss  # noqa: E402
from make_tiny_ss import gguf, upstream  # noqa: E402

# The tiny flow: an 8³ grid, 3 heads of 32 values (5 rotary frequencies per axis and one padded pair, as 21 per axis
# and one pair for the heads of 128 of the real model), an MLP of int(96 * 5.3334) = 512 as 8192 for 1536.
FLOW = dict(resolution=8, in_channels=8, out_channels=8, model_channels=96, cond_channels=64, num_blocks=2,
            num_heads=3, mlp_ratio=5.3334, pe_mode="rope", share_mod=True, initialization="scaled",
            qk_rms_norm=True, qk_rms_norm_cross=True, dtype="float32")
VOXELS = 40

# The sampler: as SHAPE_24 of blip3d/infer/presets.py, with 6 steps (the last ones unguided).
STEPS, CFG, RESCALE, INTERVAL, RESCALE_T = 6, 7.5, 0.5, (0.6, 1.0), 3.0
TIMESTEP = 0.7


def attention_stand_in():
    """A module for xformers.ops with memory_efficient_attention and fmha.BlockDiagonalMask, on torch: each query segment attends
    to its key segment, with the scale 1 / sqrt(head size). Tensors are (1, tokens, heads, channels)."""
    class BlockDiagonalMask:
        def __init__(self, q_seqlen, kv_seqlen):
            self.q_seqlen, self.kv_seqlen = list(q_seqlen), list(kv_seqlen)

        @classmethod
        def from_seqlens(cls, q_seqlen, kv_seqlen=None):
            return cls(q_seqlen, kv_seqlen if kv_seqlen is not None else q_seqlen)

    def memory_efficient_attention(q, k, v, mask):
        out, qo, ko = [], 0, 0
        for nq, nk in zip(mask.q_seqlen, mask.kv_seqlen):
            qs, ks, vs = (t[0, o:o + n].transpose(0, 1) for t, o, n in ((q, qo, nq), (k, ko, nk), (v, ko, nk)))
            scores = qs @ ks.transpose(-1, -2) / math.sqrt(q.shape[-1])
            out.append((scores.softmax(-1) @ vs).transpose(0, 1))
            qo, ko = qo + nq, ko + nk
        return torch.cat(out, 0)[None]

    return types.SimpleNamespace(memory_efficient_attention=memory_efficient_attention,
                                 fmha=types.SimpleNamespace(BlockDiagonalMask=BlockDiagonalMask))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ss.ROOT, ".cache", "tiny")
    os.makedirs(out, exist_ok=True)
    sparse = upstream.trellis2("modules.sparse")
    upstream.trellis2("modules.sparse.config").ATTN = "xformers"
    ops = attention_stand_in()
    sys.modules["xformers"] = types.SimpleNamespace(ops=ops)
    sys.modules["xformers.ops"] = ops
    flows = upstream.trellis2("models.structured_latent_flow")
    conn = upstream.blip3d("cond.connector")
    stamp = upstream.blip3d("cond.stamp")
    assemble = upstream.blip3d("cond.assemble")
    schedule = upstream.blip3d("infer.schedule")
    presets = upstream.blip3d("infer.presets")

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    flow = flows.SLatFlowModel(**FLOW).eval()
    connector = conn.Connector(**ss.CONNECTOR).eval()
    views = stamp.ViewCodes(n=ss.VIEWS, dim=ss.CONNECTOR["dim"], scale=0.2)
    ss.randomize(flow, generator)
    ss.randomize(connector, generator)
    for m in (flow, connector, views):
        m.requires_grad_(False)
    connector.seg_code = connector.seg_code.float()
    connector.patch_code = connector.patch_code.float()
    views.table = views.table.float()
    recs = ss.records(generator)

    metadata = {"general.architecture": "blip3d", "general.name": "tiny-blip3d-shape", "blip3d.tower": "shape",
                "blip3d.resolution": FLOW["resolution"]}
    tensors = ss.tower_tensors(flow, connector, views)
    print("tiny_blip3d_shape")
    gguf.write_gguf(os.path.join(out, "tiny_blip3d_shape.gguf"), metadata, tensors)

    # Voxels in the order of argwhere: row-major over the grid.
    r = FLOW["resolution"]
    cells = torch.randperm(r ** 3, generator=generator)[:VOXELS].sort().values
    grid = torch.stack([cells // (r * r), cells // r % r, cells % r], 1).int()
    coords = torch.cat([torch.zeros(VOXELS, 1, dtype=torch.int32), grid], 1)
    ss.save_values("tiny_shape_coords", grid.float())

    conds = {}
    for name in ("text", "image"):
        c, u = assemble.cond_uncond(connector, views, recs[name], dtype=torch.float32, device="cpu")
        conds[name] = (c, u)
        ss.save_values(f"tiny_shape_{name}_cond", c)
        ss.save_values(f"tiny_shape_{name}_uncond", u)

    ch = FLOW["in_channels"]
    x = torch.randn(VOXELS, ch, generator=generator)
    with torch.no_grad():
        v = flow(sparse.SparseTensor(x, coords), torch.tensor([TIMESTEP * 1000.0]), conds["text"][0]).feats
    ss.save_values("tiny_shape_x", x)
    ss.save_values("tiny_shape_velocity", v)
    print(f"  velocity std {v.std():.3f}")

    # blip3d's sample_shape on the CPU, with its own time grid and guidance.
    p = presets.StageParams(STEPS, CFG, RESCALE, INTERVAL, RESCALE_T)
    noise = torch.randn(VOXELS, ch, generator=generator)
    ss.save_values("tiny_shape_noise", noise)
    cond, uncond = conds["image"]
    feats = noise
    ts = schedule.t_seq(p.steps, p.rescale_t)
    with torch.no_grad():
        for i in range(p.steps):
            t, tp = float(ts[i]), float(ts[i + 1])
            xs = sparse.SparseTensor(feats, coords)
            tt = torch.tensor([t * 1000.0])
            vp = flow(xs, tt, cond).feats.float()
            vn = flow(xs, tt, uncond).feats.float() if schedule.needs_uncond(p, t) else None
            feats = feats - (t - tp) * schedule.guided(vp, vn, feats.float(), t, p)
            ss.save_values(f"tiny_shape_step_{i}", feats)
    print(f"  {sum(schedule.needs_uncond(p, float(t)) for t in ts[:-1])} of {STEPS} steps guided")


if __name__ == "__main__":
    main()
