"""
A tiny GGUF file and reference data for the texture tests of tools.doji.blip-3d (TinyTextureTest.cs).

  tiny_blip3d_tex.gguf   a tiny random BLIP-3D texture tower: the TRELLIS.2 SLatFlowModel (flow.*) whose input is the
                         noisy texture latent and the shape latent of the same voxels, the xf2 connector (connector.*)
                         and the view codes (views.table), with the names of blip3d's Blip3DTower

The references come from the upstream code (tools/upstream.py): the flow for one velocity on a set of voxels, and
blip3d's sample_tex loop for a few steps with guidance and rescale. The records are those of make_tiny_ss.py, read
from its reference data. The
attention stand-in is the one of make_tiny_shape.py. The file goes to <out> (default .cache/tiny), the reference data to
Tests/Editor/Resources.

  .venv/Scripts/python tiny_pipelines/make_tiny_tex.py [out]
"""
import os
import sys
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiny_shape as shape  # noqa: E402
import make_tiny_ss as ss  # noqa: E402
from make_tiny_ss import gguf, upstream  # noqa: E402

# As the shape flow of make_tiny_shape.py, with the shape latent after the texture latent in the input (16 = 8 + 8, as
# 64 = 32 + 32 of the real model).
TEX_CHANNELS = 8
FLOW = dict(shape.FLOW, in_channels=2 * TEX_CHANNELS, out_channels=TEX_CHANNELS)
VOXELS = 40

# The sampler: as TEXT_TEX of blip3d/infer/presets.py, with 6 steps and a wider guidance interval, so that more than
# one step is guided.
STEPS, CFG, RESCALE, INTERVAL, RESCALE_T = 6, 3.0, 0.7, (0.6, 1.0), 5.0
TIMESTEP = 0.7


def load(name, dtype=np.float32):
    return np.loadtxt(os.path.join(ss.RESOURCES, name + ".txt"), delimiter=",", dtype=dtype, ndmin=1)


def saved_records():
    """The text and single-image records of make_tiny_ss.py, from its reference data, which the tests also load."""
    in_dim, d = ss.CONNECTOR["in_dim"], ss.FLOW["cond_channels"]
    text_keep = torch.from_numpy(load("tiny_ss_text_qwen_keep").astype(bool))
    text = {"modality": "t", "qwen": torch.from_numpy(load("tiny_ss_text_qwen")).reshape(-1, in_dim),
            "qwen_keep": text_keep}
    keep = torch.from_numpy(load("tiny_ss_image_qwen_keep").astype(bool))
    image = {"modality": "i1", "qwen": torch.from_numpy(load("tiny_ss_image_qwen")).reshape(-1, in_dim),
             "qwen_keep": keep, "qwen_rc": torch.from_numpy(load("tiny_ss_image_qwen_rc")).reshape(-1, 2),
             "dino": torch.from_numpy(load("tiny_ss_image_dino")).reshape(-1, d),
             "dino_keep": torch.from_numpy(load("tiny_ss_image_dino_keep").astype(bool)),
             "dino_views": torch.from_numpy(load("tiny_ss_image_dino_views").astype(np.int64))}
    return {"text": text, "image": image}


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ss.ROOT, ".cache", "tiny")
    os.makedirs(out, exist_ok=True)
    sparse = upstream.trellis2("modules.sparse")
    upstream.trellis2("modules.sparse.config").ATTN = "xformers"
    ops = shape.attention_stand_in()
    sys.modules["xformers"] = types.SimpleNamespace(ops=ops)
    sys.modules["xformers.ops"] = ops
    flows = upstream.trellis2("models.structured_latent_flow")
    conn = upstream.blip3d("cond.connector")
    stamp = upstream.blip3d("cond.stamp")
    assemble = upstream.blip3d("cond.assemble")
    schedule = upstream.blip3d("infer.schedule")
    presets = upstream.blip3d("infer.presets")

    torch.manual_seed(1)
    generator = torch.Generator().manual_seed(1)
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
    recs = saved_records()

    metadata = {"general.architecture": "blip3d", "general.name": "tiny-blip3d-tex", "blip3d.tower": "tex",
                "blip3d.resolution": FLOW["resolution"]}
    tensors = ss.tower_tensors(flow, connector, views)
    print("tiny_blip3d_tex")
    gguf.write_gguf(os.path.join(out, "tiny_blip3d_tex.gguf"), metadata, tensors)

    r = FLOW["resolution"]
    cells = torch.randperm(r ** 3, generator=generator)[:VOXELS].sort().values
    grid = torch.stack([cells // (r * r), cells // r % r, cells % r], 1).int()
    coords = torch.cat([torch.zeros(VOXELS, 1, dtype=torch.int32), grid], 1)
    ss.save_values("tiny_tex_coords", grid.float())
    shape_latent = torch.randn(VOXELS, TEX_CHANNELS, generator=generator)
    ss.save_values("tiny_tex_shape", shape_latent)

    conds = {name: assemble.cond_uncond(connector, views, recs[name], dtype=torch.float32, device="cpu")
             for name in ("text", "image")}

    x = torch.randn(VOXELS, TEX_CHANNELS, generator=generator)
    with torch.no_grad():
        v = flow(sparse.SparseTensor(torch.cat([x, shape_latent], 1), coords), torch.tensor([TIMESTEP * 1000.0]),
                 conds["text"][0]).feats
    ss.save_values("tiny_tex_x", x)
    ss.save_values("tiny_tex_velocity", v)
    print(f"  velocity std {v.std():.3f}")

    # blip3d's sample_tex on the CPU, with its own time grid and guidance.
    p = presets.StageParams(STEPS, CFG, RESCALE, INTERVAL, RESCALE_T)
    noise = torch.randn(VOXELS, TEX_CHANNELS, generator=generator)
    ss.save_values("tiny_tex_noise", noise)
    cond, uncond = conds["image"]
    feats = noise
    ts = schedule.t_seq(p.steps, p.rescale_t)
    with torch.no_grad():
        for i in range(p.steps):
            t, tp = float(ts[i]), float(ts[i + 1])
            xin = sparse.SparseTensor(torch.cat([feats, shape_latent], 1), coords)
            tt = torch.tensor([t * 1000.0])
            vp = flow(xin, tt, cond).feats.float()
            vn = flow(xin, tt, uncond).feats.float() if schedule.needs_uncond(p, t) else None
            feats = feats - (t - tp) * schedule.guided(vp, vn, feats, t, p)
            ss.save_values(f"tiny_tex_step_{i}", feats)
    print(f"  {sum(schedule.needs_uncond(p, float(t)) for t in ts[:-1])} of {STEPS} steps guided")


if __name__ == "__main__":
    main()
