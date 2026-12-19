"""
The DINOv3 tokens of a real image with the real float32 weights, for RealImageTest.cs of tools.doji.blip-3d.

Runs blip3d's image preparation and TRELLIS.2's feature extraction (tools/upstream.py) with transformers on the CPU, on
the checkpoint that tools/convert_dino.py downloads. Writes to .cache/real:
  <name>.png          the image, as PNG with its alpha channel
  <name>.dino         the tokens, float32, (1029, 1024)

Needs transformers and Pillow, which the tiny pipeline venv of tools.doji.diffusers has:
  ../tools.doji.diffusers/tools/tiny_pipelines/.venv/Scripts/python tools/make_dino_reference.py <image> <name>
"""
import os
import sys

import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import upstream  # noqa: E402


def main():
    from transformers import DINOv3ViTModel
    prep = upstream.blip3d("cond.prep")
    path, name = sys.argv[1:]
    out = os.path.join(ROOT, ".cache", "real")
    os.makedirs(out, exist_ok=True)
    image = Image.open(path)
    image.save(os.path.join(out, name + ".png"))
    model = DINOv3ViTModel.from_pretrained(os.path.join(ROOT, ".cache", "weights", "dinov3-vitl16"),
                                           dtype=torch.float32).eval()
    x = prep.dino_pixels(prep.dino_view(image), 512)[None]
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    with torch.no_grad():
        x = (x - mean) / std
        h, rope = model.embeddings(x, bool_masked_pos=None), model.rope_embeddings(x)
        for layer in model.model.layer:
            h = layer(h, position_embeddings=rope)
        h = torch.nn.functional.layer_norm(h, h.shape[-1:])
    h[0].contiguous().numpy().tofile(os.path.join(out, name + ".dino"))
    print(name, image.size, image.mode, tuple(h.shape))


if __name__ == "__main__":
    main()
