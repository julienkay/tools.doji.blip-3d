"""
Tiny GGUF files and reference data for the decoder tests of tools.doji.blip-3d (TinyShapeDecoderTest.cs,
TinyTextureDecoderTest.cs).

  tiny_trellis2_shape_dec.gguf       a tiny random TRELLIS.2 FlexiDualGridVaeDecoder with the tensor names of
                                     shape_dec_next_dc_f16c32_fp16, and random latent statistics (latent_mean,
                                     latent_std), all float32
  tiny_trellis2_shape_dec_f16.gguf   the same with the matrices and convolutions in float16, as the real checkpoint
  tiny_trellis2_tex_dec_f16.gguf     a tiny random TRELLIS.2 texture decoder (a SparseUnetVaeDecoder that takes its
                                     subdivisions) with the tensor names of tex_dec_next_dc_f16c32_fp16, in float16

The matrices and convolutions hold float16 values, so both files hold the same numbers and share the references.

The references come from the upstream code (tools/upstream.py): the SparseUnetVaeDecoder of TRELLIS.2 on a blob of
voxels, with its predicted subdivisions, and o_voxel's flexible_dual_grid_to_mesh on its output; the texture decoder on
the same voxels, guided by those subdivisions as blip3d's decode does. The sparse convolutions
of TRELLIS.2 need flex_gemm and the mesh extraction o_voxel's CUDA hash map, which have no CPU build: stand-ins compute
the same submanifold convolution (offset (a, b, c) of the (Co, 3, 3, 3, Ci) weight reads the voxel at
(x + a - 1, y + b - 1, z + c - 1), as flex_gemm's neighbor map) and the same lookups with torch and a dict.
The file goes to <out> (default .cache/tiny), the reference data to Tests/Editor/Resources.

  .venv/Scripts/python tiny_pipelines/make_tiny_shape_dec.py [out]
"""
import importlib.util
import math
import os
import sys
import types

import numpy as np
import torch

os.environ["SPARSE_CONV_BACKEND"] = "flex_gemm"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_tiny_ss as ss  # noqa: E402
from convert_ss_decoder import to_gguf  # noqa: E402
from make_tiny_ss import gguf, upstream  # noqa: E402

# The tiny decoder: 4 levels as the 5 of the real one ([1024, 512, 256, 128, 64], blocks [4, 16, 8, 4, 0]), on a
# latent grid of 8³ decoded to 64³ (32³ to 512³ in the real one).
DECODER = dict(model_channels=[32, 16, 16, 8], latent_channels=8, num_blocks=[1, 2, 1, 0],
               block_type=["SparseConvNeXtBlock3d"] * 4, up_block_type=["SparseResBlockC2S3d"] * 3,
               block_args=[{}] * 4)
LATENT_RESOLUTION = 8
RESOLUTION = LATENT_RESOLUTION * 2 ** (len(DECODER["num_blocks"]) - 1)
VOXEL_MARGIN = 0.5
SUBDIV_SCALE = 1000.0
MARGIN = 0.05


def submanifold_conv3d(feats, coords, shape, weight, bias=None, neighbor_cache=None, dilation=(1, 1, 1)):
    """flex_gemm's sparse_submanifold_conv3d on the CPU: out[n] = bias + sum over (a, b, c) of
    W[:, a, b, c, :] x[voxel at coords[n] + (a - 1, b - 1, c - 1)]."""
    if neighbor_cache is None:
        index = {tuple(c): i for i, c in enumerate(coords[:, 1:].tolist())}
        rows = []
        for x, y, z in coords[:, 1:].tolist():
            rows.append([index.get((x + a - 1, y + b - 1, z + c - 1), -1)
                         for a in range(3) for b in range(3) for c in range(3)])
        neighbor_cache = torch.tensor(rows, dtype=torch.long)
    co, ci = weight.shape[0], weight.shape[-1]
    padded = torch.cat([feats, torch.zeros(1, ci, dtype=feats.dtype)], 0)
    gathered = padded[neighbor_cache.clamp(min=-1) % (feats.shape[0] + 1)]       # -1 reads the zero row
    out = gathered.reshape(feats.shape[0], 27 * ci) @ weight.reshape(co, 27 * ci).T
    if bias is not None:
        out = out + bias
    return out, neighbor_cache


def flex_gemm_stand_in():
    spconv = types.SimpleNamespace(sparse_submanifold_conv3d=submanifold_conv3d,
                                   set_algorithm=lambda *a: None, set_hashmap_ratio=lambda *a: None)
    ops = types.SimpleNamespace(spconv=spconv)
    module = types.ModuleType("flex_gemm")
    module.ops = ops
    sys.modules["flex_gemm"] = module
    sys.modules["flex_gemm.ops"] = ops
    sys.modules["flex_gemm.ops.spconv"] = spconv


def flexible_dual_grid():
    """o_voxel.convert.flexible_dual_grid with a dict for the CUDA hash map of o_voxel._C."""
    table = {}

    def insert(keys, vals, coords, w, h, d):
        table.clear()
        for i, c in enumerate(coords[:, 1:].tolist()):
            table[tuple(c)] = i

    def lookup(keys, vals, coords, w, h, d):
        return torch.tensor([table.get(tuple(c), 0xFFFFFFFF) for c in coords[:, 1:].tolist()], dtype=torch.int64)

    o_voxel = types.ModuleType("o_voxel")
    o_voxel.__path__ = []
    o_voxel._C = types.SimpleNamespace(hashmap_insert_3d_idx_as_val_cuda=insert, hashmap_lookup_3d_cuda=lookup)
    sys.modules["o_voxel"] = o_voxel
    convert = types.ModuleType("o_voxel.convert")
    convert.__path__ = []
    sys.modules["o_voxel.convert"] = convert
    path = os.path.join(upstream.TRELLIS2, "o-voxel", "o_voxel", "convert", "flexible_dual_grid.py")
    spec = importlib.util.spec_from_file_location("o_voxel.convert.flexible_dual_grid", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def randomize(module, generator):
    """Random weights everywhere (TRELLIS.2 zeroes conv2 and the last MLP layer of each block): matrices and
    convolutions get std 1 / sqrt(fan-in), norm weights 1 + 0.1 noise, biases 0.1 noise."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=generator) / math.sqrt(p[0].numel()))
            elif "norm" in name:
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=generator))
            else:
                p.copy_(0.1 * torch.randn(p.shape, generator=generator))


def blob(generator, r):
    """The voxels of a random lumpy ball in an r³ grid, in the row-major order of argwhere."""
    g = torch.arange(r, dtype=torch.float32)
    x, y, z = torch.meshgrid(g, g, g, indexing="ij")
    c = (r - 1) / 2
    d = ((x - c) ** 2 + (y - c) ** 2 + (z - c) ** 2).sqrt()
    noise = torch.rand(r, r, r, generator=generator)
    occupied = (d < r * 0.3) | ((d < r * 0.45) & (noise > 0.6))
    return torch.argwhere(occupied).int()


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ss.ROOT, ".cache", "tiny")
    os.makedirs(out, exist_ok=True)
    flex_gemm_stand_in()
    sparse = upstream.trellis2("modules.sparse")
    unet = upstream.trellis2("models.sc_vaes.sparse_unet_vae")
    fdg = flexible_dual_grid()

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    decoder = unet.SparseUnetVaeDecoder(7, DECODER["model_channels"], DECODER["latent_channels"], DECODER["num_blocks"],
                                        DECODER["block_type"], DECODER["up_block_type"], DECODER["block_args"]).eval()
    randomize(decoder, generator)
    # Large subdivision logits: few fall near 0, where float error could flip a child.
    with torch.no_grad():
        for name, p in decoder.named_parameters():
            if ".to_subdiv." in name:
                p.mul_(SUBDIV_SCALE)
        # Values that float16 holds, for the float16 file.
        for p in decoder.parameters():
            if p.ndim >= 2:
                p.copy_(p.half().float())
    decoder.requires_grad_(False)
    channels = DECODER["latent_channels"]
    mean = 0.5 * torch.randn(channels, generator=generator)
    std = 1 + 0.5 * torch.rand(channels, generator=generator)

    tensors = {name: p.detach().float().numpy() for name, p in decoder.state_dict().items()}
    tensors["latent_mean"] = mean.numpy()
    tensors["latent_std"] = std.numpy()
    metadata = {"general.architecture": "trellis2_shape_dec", "general.name": "tiny-trellis2-shape-dec",
                "trellis2_shape_dec.resolution": RESOLUTION, "trellis2_shape_dec.voxel_margin": VOXEL_MARGIN}
    print("tiny_trellis2_shape_dec")
    gguf.write_gguf(os.path.join(out, "tiny_trellis2_shape_dec.gguf"), metadata,
                    {k: tensors[k] for k in sorted(tensors)})
    half = to_gguf({k: v.astype(np.float16) if v.ndim >= 2 else v for k, v in tensors.items()})
    gguf.write_gguf(os.path.join(out, "tiny_trellis2_shape_dec_f16.gguf"), metadata, half)

    grid = blob(generator, LATENT_RESOLUTION)
    n = grid.shape[0]
    coords = torch.cat([torch.zeros(n, 1, dtype=torch.int32), grid], 1)
    # A latent whose subdivision logits all keep a margin from 0, so that float error cannot flip a child.
    for attempt in range(100):
        latent = torch.randn(n, channels, generator=generator)
        with torch.no_grad():
            h, subs = decoder(sparse.SparseTensor(latent * std + mean, coords), return_subs=True)
        margin = min(float(s.feats.abs().min()) for s in subs)
        if margin > MARGIN:
            break
    else:
        raise SystemExit(f"No latent with subdivision logits at least {MARGIN} from 0.")
    print(f"  latent {attempt}: subdivision margin {margin:.4f}")
    ss.save_values("tiny_shape_dec_coords", grid.float())
    ss.save_values("tiny_shape_dec_latent", latent)
    for i, sub in enumerate(subs):
        ss.save_values(f"tiny_shape_dec_subdiv_{i}", sub.feats)
    ss.save_values("tiny_shape_dec_out_coords", h.coords[:, 1:].float())
    ss.save_values("tiny_shape_dec_out", h.feats)
    print(f"  voxels {n} -> " + " -> ".join(str(int((s.feats > 0).sum())) for s in subs))

    # FlexiDualGridVaeDecoder.forward, eval branch, without fill_holes.
    feats = h.feats
    vertices = (1 + 2 * VOXEL_MARGIN) * torch.sigmoid(feats[:, 0:3]) - VOXEL_MARGIN
    intersected = feats[:, 3:6] > 0
    quad_lerp = torch.nn.functional.softplus(feats[:, 6:7])
    mesh_v, mesh_f = fdg.flexible_dual_grid_to_mesh(h.coords[:, 1:], vertices, intersected, quad_lerp,
                                                    aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                                                    grid_size=RESOLUTION, train=False)
    ss.save_values("tiny_shape_dec_mesh_vertices", mesh_v)
    ss.save_values("tiny_shape_dec_mesh_faces", mesh_f.float())
    print(f"  mesh {mesh_v.shape[0]} vertices, {mesh_f.shape[0]} faces")

    texture_decoder(out, unet, sparse, coords, subs)


def texture_decoder(out, unet, sparse, coords, subs):
    """The texture decoder: the levels of the shape decoder without to_subdiv, 6 outputs (blip3d's PBR_LAYOUT), its
    own latent statistics, on the voxels of the shape decoder's reference with its subdivisions."""
    generator = torch.Generator().manual_seed(2)
    decoder = unet.SparseUnetVaeDecoder(6, DECODER["model_channels"], DECODER["latent_channels"], DECODER["num_blocks"],
                                        DECODER["block_type"], DECODER["up_block_type"], DECODER["block_args"],
                                        pred_subdiv=False).eval()
    randomize(decoder, generator)
    with torch.no_grad():
        for p in decoder.parameters():
            if p.ndim >= 2:
                p.copy_(p.half().float())
    decoder.requires_grad_(False)
    channels = DECODER["latent_channels"]
    mean = 0.5 * torch.randn(channels, generator=generator)
    std = 1 + 0.5 * torch.rand(channels, generator=generator)
    tensors = {name: p.detach().float().numpy() for name, p in decoder.state_dict().items()}
    tensors["latent_mean"] = mean.numpy()
    tensors["latent_std"] = std.numpy()
    metadata = {"general.architecture": "trellis2_tex_dec", "general.name": "tiny-trellis2-tex-dec",
                "trellis2_tex_dec.resolution": RESOLUTION}
    print("tiny_trellis2_tex_dec_f16")
    half = to_gguf({k: v.astype(np.float16) if v.ndim >= 2 else v for k, v in tensors.items()})
    gguf.write_gguf(os.path.join(out, "tiny_trellis2_tex_dec_f16.gguf"), metadata, half)

    latent = torch.randn(coords.shape[0], channels, generator=generator)
    guide = [s.replace(s.feats) for s in subs]
    with torch.no_grad():
        h = decoder(sparse.SparseTensor(latent * std + mean, coords), guide_subs=guide) * 0.5 + 0.5
    ss.save_values("tiny_tex_dec_latent", latent)
    ss.save_values("tiny_tex_dec_out_coords", h.coords[:, 1:].float())
    ss.save_values("tiny_tex_dec_out", h.feats)
    print(f"  {h.feats.shape[0]} voxels, attributes in [{float(h.feats.min()):.2f}, {float(h.feats.max()):.2f}]")


if __name__ == "__main__":
    main()
