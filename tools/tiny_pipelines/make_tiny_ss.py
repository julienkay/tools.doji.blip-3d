"""
Tiny GGUF files and reference data for the sparse structure tests of tools.doji.blip-3d (TinySparseStructureTest.cs).

  tiny_blip3d_ss.gguf        a tiny random BLIP-3D sparse structure tower: the TRELLIS.2 SparseStructureFlowModel
                             (flow.*), the xf2 connector (connector.*) and the view codes (views.table), with the names
                             of blip3d's Blip3DTower
  tiny_blip3d_ss_q8_0.gguf   the same in Q8_0, for the matrices whose rows fit the blocks of 32 values

The references come from the upstream code (tools/upstream.py): blip3d's cond_uncond for the conditioning of a text,
a single-image and a multi-image record, the flow for one velocity, and TRELLIS.2's FlowEulerGuidanceIntervalSampler
for a few steps with guidance and rescale. The references of the Q8_0 file come from the same code with the values the
file holds. The files go to <out> (default .cache/tiny), the reference data to Tests/Editor/Resources.

  .venv/Scripts/python tiny_pipelines/make_tiny_ss.py [out]
"""
import copy
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
import gguf_writer as gguf  # noqa: E402
import upstream  # noqa: E402

RESOURCES = os.path.join(ROOT, "tools.doji.blip-3d", "Tests", "Editor", "Resources")

# The tiny flow: 4³ tokens, 3 heads of 32 values (5 rotary frequencies per axis and one padded pair, as 21 per axis
# and one pair for the heads of 128 of the real model), an MLP of int(96 * 5.3334) = 512 as 8192 for 1536.
FLOW = dict(resolution=4, in_channels=8, out_channels=8, model_channels=96, cond_channels=64, num_blocks=2,
            num_heads=3, mlp_ratio=5.3334, pe_mode="rope", share_mod=True, initialization="scaled",
            qk_rms_norm=True, qk_rms_norm_cross=True, dtype="float32")
# The tiny connector: Qwen hidden size 48, 2 heads of 32, the patch table 4 x 4.
CONNECTOR = dict(in_dim=48, dim=64, n_blocks=2, n_heads=2, mlp_ratio=4.0, patch_lattice=4, code_scale=0.2)
VIEWS = 16

# The sampler: as RELEASED_SS of blip3d/infer/presets.py, with 6 steps (the last one unguided).
STEPS, CFG, RESCALE, INTERVAL, RESCALE_T = 6, 7.5, 0.7, (0.6, 1.0), 5.0
TIMESTEP = 0.7


def save_values(name, values):
    values = np.asarray(values, dtype=np.float32).flatten()
    with open(os.path.join(RESOURCES, name + ".txt"), "w", newline="\n") as f:
        f.write(",".join(format(float(v), ".9g") for v in values))
    print(f"  wrote {name} ({values.size} values)")


def randomize(module, generator):
    """Random weights everywhere: the scaled initialization of TRELLIS.2 zeroes the modulation and output layers.
    Matrices get std 1/sqrt(in), norm weights 1 + 0.1 noise, biases and other vectors 0.1 noise."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=generator) / math.sqrt(p.shape[-1]))
            elif "norm" in name or name.endswith("gamma"):
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=generator))
            else:
                p.copy_(0.1 * torch.randn(p.shape, generator=generator))


def fp16(t):
    """Values that float16 holds: the encoder records keep their features in float16."""
    return t.to(torch.float16).to(torch.float32)


def records(generator, in_dim=None, cond_dim=None):
    """A text, a single-image and a two-image record, in the layout of blip3d.cond.encoder.CondEncoder.encode."""
    i, d = in_dim or CONNECTOR["in_dim"], cond_dim or FLOW["cond_channels"]
    text = {"modality": "t", "qwen": fp16(torch.randn(10, i, generator=generator)),
            "qwen_keep": torch.ones(10, dtype=torch.bool)}

    def image_record(views, grid):
        # Per view: 2 structural tokens, the image tokens of a grid x grid view (after the 2 x 2 merge), 1 structural
        # token; then 3 text tokens. Structural tokens are not kept.
        ids, keep, rc, qv = [], [], [], []
        for v in range(views):
            for k in range(2 + grid * grid + 1):
                image = 2 <= k < 2 + grid * grid
                keep.append(image)
                j = k - 2
                rc.append([((j // grid) + 0.5) / grid, ((j % grid) + 0.5) / grid] if image else [-1.0, -1.0])
                qv.append(v if image else -1)
        for _ in range(3):
            keep.append(True)
            rc.append([-1.0, -1.0])
            qv.append(-1)
        t = len(keep)
        nd = 5  # DINO tokens per view (1029 for a 512² view)
        record = {"modality": "i1" if views == 1 else "im", "qwen": fp16(torch.randn(t, i, generator=generator)),
                  "qwen_keep": torch.tensor(keep), "qwen_rc": torch.tensor(rc, dtype=torch.float32),
                  "dino": fp16(torch.randn(views * nd, d, generator=generator)),
                  "dino_keep": torch.ones(views * nd, dtype=torch.bool),
                  "dino_views": torch.arange(views, dtype=torch.long).repeat_interleave(nd)}
        if views > 1:
            record["qwen_views"] = torch.tensor(qv, dtype=torch.long)
        return record

    return {"text": text, "image": image_record(1, 3), "multiview": image_record(2, 2)}


def tower_tensors(flow, connector, views):
    """The tensors of the GGUF file, in Blip3DTower names. The complex RoPE table is left out: it is built in code."""
    out = {}
    for prefix, module in (("flow.", flow), ("connector.", connector), ("views.", views)):
        for key, value in module.state_dict().items():
            if value.is_complex():
                continue
            out[prefix + key] = value.detach().float().numpy()
    return out


def load_values(flow, connector, views, values):
    for prefix, module in (("flow.", flow), ("connector.", connector), ("views.", views)):
        state = module.state_dict()
        module.load_state_dict({k: torch.from_numpy(values[prefix + k].copy()).reshape(v.shape) if prefix + k in values
                                else v for k, v in state.items()})


def references(tag, flow, connector, views, recs, generator_seed):
    assemble = upstream.blip3d("cond.assemble")
    samplers = upstream.trellis2("pipelines.samplers.flow_euler")
    conds = {}
    for name, record in recs.items():
        c, u = assemble.cond_uncond(connector, views, record, dtype=torch.float32, device="cpu")
        conds[name] = (c, u)
        save_values(f"{tag}_{name}_cond", c)
        save_values(f"{tag}_{name}_uncond", u)

    g = torch.Generator().manual_seed(generator_seed)
    r, ch = FLOW["resolution"], FLOW["in_channels"]
    x = torch.randn(1, ch, r, r, r, generator=g)
    cond, uncond = conds["text"]
    with torch.no_grad():
        v = flow(x, torch.tensor([TIMESTEP * 1000.0]), cond)
    save_values(f"{tag}_x", x)
    save_values(f"{tag}_velocity", v)

    noise = torch.randn(1, ch, r, r, r, generator=g)
    save_values(f"{tag}_noise", noise)
    cond, uncond = conds["image"]
    with torch.no_grad():
        out = samplers.FlowEulerGuidanceIntervalSampler(sigma_min=1e-5).sample(
            flow, noise, cond=cond, neg_cond=uncond, verbose=False, steps=STEPS, guidance_strength=CFG,
            guidance_rescale=RESCALE, guidance_interval=list(INTERVAL), rescale_t=RESCALE_T)
    for i, step in enumerate(out.pred_x_t):
        save_values(f"{tag}_step_{i}", step)
    return v


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, ".cache", "tiny")
    os.makedirs(out, exist_ok=True)
    os.makedirs(RESOURCES, exist_ok=True)
    flows = upstream.trellis2("models.sparse_structure_flow")
    conn = upstream.blip3d("cond.connector")
    stamp = upstream.blip3d("cond.stamp")

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    flow = flows.SparseStructureFlowModel(**FLOW).eval()
    connector = conn.Connector(**CONNECTOR).eval()
    views = stamp.ViewCodes(n=VIEWS, dim=CONNECTOR["dim"], scale=0.2)
    randomize(flow, generator)
    randomize(connector, generator)
    for m in (flow, connector, views):
        m.requires_grad_(False)
    # The codes are float32 here; the checkpoints store them in bfloat16, which float32 holds exactly.
    connector.seg_code = connector.seg_code.float()
    connector.patch_code = connector.patch_code.float()
    views.table = views.table.float()
    recs = records(generator)

    metadata = {"general.architecture": "blip3d", "general.name": "tiny-blip3d-ss", "blip3d.tower": "ss",
                "blip3d.resolution": FLOW["resolution"]}
    tensors = tower_tensors(flow, connector, views)

    print("tiny_blip3d_ss")
    gguf.write_gguf(os.path.join(out, "tiny_blip3d_ss.gguf"), metadata, tensors)
    v = references("tiny_ss", flow, connector, views, recs, 1)

    print("tiny_blip3d_ss_q8_0")
    q8, values = gguf.quantize_q8_0(tensors, keep_f32={"connector.seg_code", "connector.patch_code", "views.table"})
    gguf.write_gguf(os.path.join(out, "tiny_blip3d_ss_q8_0.gguf"), metadata, q8)
    flow_q, connector_q, views_q = copy.deepcopy(flow), copy.deepcopy(connector), copy.deepcopy(views)
    load_values(flow_q, connector_q, views_q, values)
    vq = references("tiny_ss_q8_0", flow_q, connector_q, views_q, recs, 1)
    print(f"  Q8_0 changes the velocity by up to {np.abs((vq - v).numpy()).max():.2e} (velocity std {v.std():.2e})")

    # The records, for the C# side of the conditioning.
    for name, record in recs.items():
        for key, value in record.items():
            if torch.is_tensor(value):
                save_values(f"tiny_ss_{name}_{key}", value.float())


if __name__ == "__main__":
    main()
