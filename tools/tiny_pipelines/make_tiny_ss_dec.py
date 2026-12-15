"""
A tiny GGUF file and reference data for the sparse structure decoder tests of tools.doji.blip-3d
(TinySparseStructureDecoderTest.cs).

  tiny_trellis_ss_dec.gguf   a tiny random TRELLIS SparseStructureDecoder (channels 32, 16, 8; 2 blocks per stage and
                             in the middle), with the convolutions of the blocks in float16 as the real checkpoint

The reference comes from the upstream code (TRELLIS.2's copy of the decoder, the same as TRELLIS's): the logits of a
random 8 x 4³ latent (16³), and the occupancy that blip3d's occ_to_coords takes from them (logits > 0, then a max pool
of 2). The file goes to <out> (default .cache/tiny), the reference data to Tests/Editor/Resources.

  .venv/Scripts/python tiny_pipelines/make_tiny_ss_dec.py [out]
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
import convert_ss_decoder  # noqa: E402
import gguf_writer as gguf  # noqa: E402
import upstream  # noqa: E402
from make_tiny_ss import save_values  # noqa: E402

DECODER = dict(out_channels=1, latent_channels=8, num_res_blocks=2, channels=[32, 16, 8], num_res_blocks_middle=2,
               use_fp16=False)
RESOLUTION = 4


def randomize(module, generator):
    """Random weights: convolutions std 1/sqrt(fan in), norm weights 1 + 0.1 noise, biases 0.1 noise. The scaled
    initialization zeroes the second convolution of each block."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=generator) / math.sqrt(p[0].numel()))
            elif "norm" in name:
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=generator))
            else:
                p.copy_(0.1 * torch.randn(p.shape, generator=generator))


def half_in_blocks(module):
    """The checkpoint stores the tensors of the blocks in float16 (use_fp16): round them, and return them as float16
    arrays, the others as float32."""
    out = {}
    with torch.no_grad():
        for name, p in module.named_parameters():
            if (name.startswith("blocks.") or name.startswith("middle_block.")) and "norm" not in name:
                p.copy_(p.to(torch.float16).to(torch.float32))
                out[name] = p.numpy().astype(np.float16)
            else:
                out[name] = p.numpy().astype(np.float32)
    return out


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, ".cache", "tiny")
    os.makedirs(out, exist_ok=True)
    vae = upstream.trellis2("models.sparse_structure_vae")
    generator = torch.Generator().manual_seed(0)
    decoder = vae.SparseStructureDecoder(**DECODER).eval().requires_grad_(False)
    randomize(decoder, generator)
    latent = torch.randn(1, DECODER["latent_channels"], RESOLUTION, RESOLUTION, RESOLUTION, generator=generator)
    # Scale and shift the output layer so that the logits have std 1 and about 15 % of the cells are occupied, which
    # tests the threshold and the pool better than random logits near 0.
    with torch.no_grad():
        logits = decoder(latent)
        out_conv = decoder.out_layer[2]
        out_conv.weight /= logits.std()
        out_conv.bias /= logits.std()
        out_conv.bias -= torch.quantile(decoder(latent).flatten(), 0.85)
    tensors = half_in_blocks(decoder)

    print("tiny_trellis_ss_dec")
    gguf.write_gguf(os.path.join(out, "tiny_trellis_ss_dec.gguf"),
                    convert_ss_decoder.metadata("tiny-trellis-ss-dec", "mit", "", ""),
                    convert_ss_decoder.to_gguf(tensors))

    with torch.no_grad():
        logits = decoder(latent)
    # occ_to_coords of blip3d/infer/stages.py: occupancy at the full resolution, then a max pool of 2.
    occupancy = F.max_pool3d((logits > 0).float(), 2, 2) > 0.5
    pooled = F.max_pool3d(logits, 2, 2)
    print(f"  logits std {logits.std():.3f}, {int((logits > 0).sum())} of {logits.numel()} cells occupied, "
          f"{int(occupancy.sum())} of {occupancy.numel()} after the pool")
    save_values("tiny_ss_dec_latent", latent)
    save_values("tiny_ss_dec_logits", logits)
    save_values("tiny_ss_dec_pooled", pooled)
    save_values("tiny_ss_dec_occupancy", occupancy.float())


if __name__ == "__main__":
    main()
