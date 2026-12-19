"""
Tiny GGUF files and reference data for the image conditioning tests of tools.doji.blip-3d (TinyVisionTest.cs and
ConditionImageTest.cs).

  tiny_dinov3.gguf           a tiny random DINOv3ViTModel, converted by tools/convert_dino.py
  tiny_qwen3vl.gguf          the language model of a tiny random Qwen3VLModel, with the names of llama.cpp
  tiny_mmproj_qwen3vl.gguf   its vision tower, as llama.cpp's mmproj files

The references come from blip3d's cond/prep.py and cond/stamp.py and from transformers: the framing and resizing of test
images (as SHA-256 of the bytes, which must match Pillow exactly), the DINO tokens of two views, and the vision features
and last hidden states of a prompt with two images of different sizes. With the tokenizer of Qwen3-VL in the Hugging
Face cache, also the token ids of BLIP-3D's image prompt. The files go to <out> (default .cache/tiny), the reference
data to Tests/Editor/Resources.

Needs transformers and Pillow, which the tiny pipeline venv of tools.doji.diffusers has:
  ../tools.doji.diffusers/tools/tiny_pipelines/.venv/Scripts/python tools/tiny_pipelines/make_tiny_vision.py [out]
"""
import hashlib
import json
import math
import os
import sys

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.dirname(HERE)
ROOT = os.path.dirname(TOOLS)
sys.path.insert(0, TOOLS)
sys.path.insert(0, HERE)
import convert_dino  # noqa: E402
import gguf_writer as gguf  # noqa: E402
import upstream  # noqa: E402
from make_tiny_ss import RESOURCES, save_values  # noqa: E402

prep = upstream.blip3d("cond.prep")
prompts = upstream.blip3d("cond.prompts")
stamp = upstream.blip3d("cond.stamp")

DINO_SIZE = 16
DINO = dict(hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=2, patch_size=4,
            num_register_tokens=4, image_size=DINO_SIZE)
IMAGE_TOKEN, VOCABULARY = 5, 32
TEXT = dict(vocab_size=VOCABULARY, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=32, rms_norm_eps=1e-6, max_position_embeddings=1024,
            rope_parameters={"rope_type": "default", "rope_theta": 5000000.0, "mrope_section": [6, 5, 5],
                             "mrope_interleaved": True})
VISION = dict(depth=3, hidden_size=128, intermediate_size=256, num_heads=2, patch_size=4, spatial_merge_size=2,
              temporal_patch_size=2, out_hidden_size=64, num_position_embeddings=64, deepstack_visual_indexes=[0, 1],
              hidden_act="gelu_pytorch_tanh")
IMAGES = [(24, 16), (16, 32)]  # (width, height)


def test_image(width, height, alpha):
    """A pattern that ConditionImageTest.cs computes too, with a half-transparent rim around an opaque ellipse."""
    y, x = np.mgrid[0:height, 0:width]
    rgb = [(x * 7 + y * 3) % 256, (x * y // 5) % 256, (x * 255 // width + 40 * ((x // 9 + y // 7) % 2)) % 256]
    if not alpha:
        return Image.fromarray(np.stack(rgb, -1).astype(np.uint8))
    d = (5 * x - 2 * width) ** 2 * height * height + (5 * y - 3 * height) ** 2 * width * width
    r = 3 * width * width * height * height
    a = np.where(d < r, 255, np.where(d < 2 * r, 120, 0))
    return Image.fromarray(np.stack(rgb + [a], -1).astype(np.uint8))


def digest(image):
    return f"{image.width} {image.height} {hashlib.sha256(image.convert('RGB').tobytes()).hexdigest()}"


def framing():
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import smart_resize
    lines = []
    for width, height, alpha in [(90, 70, True), (90, 70, False), (1300, 700, True), (37, 50, True), (640, 480, False)]:
        image = test_image(width, height, alpha)
        # One view and several: no limit that the test image reaches, then 256 tokens.
        for pixels in (1024 * 1024, 256 * 1024):
            view = prep.cap_image(prep.qwen_view(image), pixels)
            h, w = smart_resize(view.height, view.width, factor=32, min_pixels=65536, max_pixels=16777216)
            lines.append(f"{width} {height} {int(alpha)} qwen {pixels} {digest(view.resize((w, h), Image.BICUBIC))}")
        view = prep.dino_view(image).resize((128, 128), Image.LANCZOS)
        lines.append(f"{width} {height} {int(alpha)} dino 128 {digest(view)}")
    with open(os.path.join(RESOURCES, "condition_images.txt"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  wrote condition_images ({len(lines)} views)")


def randomize(module, generator):
    """Random weights: matrices with std 1/sqrt(in), norm weights and layer scales 1 + 0.1 noise, biases 0.1 noise."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if p.ndim >= 2 and "token" not in name and "embed" not in name:
                p.copy_(torch.randn(p.shape, generator=generator) / math.sqrt(p[0].numel()))
            elif p.ndim >= 2:
                p.copy_(torch.randn(p.shape, generator=generator) * (1 / 7 if "patch" in name else 1))
            elif name.endswith("bias"):
                p.copy_(0.1 * torch.randn(p.shape, generator=generator))
            else:
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=generator))


def dino(out, generator):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel
    config = DINOv3ViTConfig(**DINO, attn_implementation="eager")
    model = DINOv3ViTModel(config).eval().requires_grad_(False)
    randomize(model, generator)
    # The names of the published checkpoint, which has the layers at the top.
    source = {k.removeprefix("model."): v.numpy() for k, v in model.state_dict().items()}
    tensors = convert_dino.rename(source, config.to_dict())
    values = {"rope_theta": config.rope_theta, "layer_norm_eps": config.layer_norm_eps,
              "num_attention_heads": config.num_attention_heads}
    gguf.write_gguf(os.path.join(out, "tiny_dinov3.gguf"), convert_dino.metadata("tiny-dinov3", values), tensors)

    images = [test_image(90, 70, True), test_image(37, 50, True)]
    x = torch.stack([prep.dino_pixels(prep.dino_view(i), DINO_SIZE) for i in images])
    mean, std = (torch.tensor(v).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    x = (x - mean) / std
    # TRELLIS.2's DinoV3FeatureExtractor.extract_features, with the layers where this transformers version has them.
    with torch.no_grad():
        h = model.embeddings(x, bool_masked_pos=None)
        rope = model.rope_embeddings(x)
        for layer in model.model.layer:
            h = layer(h, position_embeddings=rope)
        h = torch.nn.functional.layer_norm(h, h.shape[-1:])
    save_values("tiny_dino_tokens", h.reshape(-1, h.shape[-1]))


def qwen(out, generator):
    from transformers import Qwen3VLConfig, Qwen3VLModel
    config = Qwen3VLConfig(text_config=TEXT, vision_config=VISION, image_token_id=IMAGE_TOKEN, video_token_id=6,
                           vision_start_token_id=3, vision_end_token_id=4, attn_implementation="eager")
    model = Qwen3VLModel(config).eval().requires_grad_(False)
    randomize(model, generator)
    state = {k: v.numpy() for k, v in model.state_dict().items()}

    names = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
             "self_attn.o_proj": "attn_output", "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm",
             "input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "mlp.gate_proj": "ffn_gate",
             "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down"}
    language = {"token_embd.weight": state["language_model.embed_tokens.weight"],
                "output_norm.weight": state["language_model.norm.weight"]}
    for i in range(TEXT["num_hidden_layers"]):
        for source, target in names.items():
            language[f"blk.{i}.{target}.weight"] = state[f"language_model.layers.{i}.{source}.weight"]
    gguf.write_gguf(os.path.join(out, "tiny_qwen3vl.gguf"), {
        "general.architecture": "qwen3vl", "general.name": "tiny-qwen3vl",
        "qwen3vl.block_count": TEXT["num_hidden_layers"], "qwen3vl.context_length": TEXT["max_position_embeddings"],
        "qwen3vl.embedding_length": TEXT["hidden_size"], "qwen3vl.feed_forward_length": TEXT["intermediate_size"],
        "qwen3vl.attention.head_count": TEXT["num_attention_heads"],
        "qwen3vl.attention.head_count_kv": TEXT["num_key_value_heads"],
        "qwen3vl.attention.key_length": TEXT["head_dim"],
        "qwen3vl.attention.layer_norm_rms_epsilon": TEXT["rms_norm_eps"],
        "qwen3vl.rope.freq_base": TEXT["rope_parameters"]["rope_theta"],
        "qwen3vl.rope.dimension_sections": TEXT["rope_parameters"]["mrope_section"] + [0],
        "qwen3vl.n_deepstack_layers": len(VISION["deepstack_visual_indexes"]),
    }, language)

    conv = state["visual.patch_embed.proj.weight"]
    vision = {"v.patch_embd.weight": conv[:, :, 0], "v.patch_embd.weight.1": conv[:, :, 1],
              "v.position_embd.weight": state["visual.pos_embed.weight"]}
    names = {"patch_embed.proj.bias": "v.patch_embd.bias", "merger.norm": "v.post_ln", "merger.linear_fc1": "mm.0",
             "merger.linear_fc2": "mm.2"}
    for i in range(VISION["depth"]):
        names.update({f"blocks.{i}.{s}": f"v.blk.{i}.{t}" for s, t in {
            "norm1": "ln1", "norm2": "ln2", "attn.qkv": "attn_qkv", "attn.proj": "attn_out", "mlp.linear_fc1": "ffn_up",
            "mlp.linear_fc2": "ffn_down"}.items()})
    for k, i in enumerate(VISION["deepstack_visual_indexes"]):
        names.update({f"deepstack_merger_list.{k}.{s}": f"v.deepstack.{i}.{t}" for s, t in {
            "norm": "norm", "linear_fc1": "fc1", "linear_fc2": "fc2"}.items()})
    for source, target in names.items():
        if source.endswith(".bias"):
            vision[target] = state["visual." + source]
            continue
        for kind in (".weight", ".bias"):
            vision[target + kind] = state["visual." + source + kind]
    gguf.write_gguf(os.path.join(out, "tiny_mmproj_qwen3vl.gguf"), {
        "general.architecture": "clip", "general.name": "tiny-mmproj-qwen3vl", "clip.projector_type": "qwen3vl_merger",
        "clip.vision.attention.head_count": VISION["num_heads"], "clip.vision.attention.layer_norm_epsilon": 1e-6,
        "clip.vision.spatial_merge_size": VISION["spatial_merge_size"],
    }, vision)

    # The patches of the processor: blocks of 2 x 2 patches, each (channels, 2 frames, patch, patch).
    p, m = VISION["patch_size"], VISION["spatial_merge_size"]
    patches, grids = [], []
    for width, height in IMAGES:
        a = np.asarray(test_image(width, height, False), dtype=np.float32).transpose(2, 0, 1) / 255
        a = (a - 0.5) / 0.5
        gh, gw = height // p, width // p
        a = a.reshape(3, gh // m, m, p, gw // m, m, p).transpose(1, 4, 2, 5, 0, 3, 6)
        a = np.repeat(a.reshape(gh * gw, 3, 1, p, p), 2, axis=2)
        patches.append(a.reshape(gh * gw, -1))
        grids.append([1, gh, gw])
    grids = torch.tensor(grids)
    counts = [int(g.prod()) // (m * m) for g in grids]
    ids = torch.tensor([7, 8, 3] + [IMAGE_TOKEN] * counts[0] + [4, 3] + [IMAGE_TOKEN] * counts[1] + [4, 9, 10, 11])
    pixels = torch.from_numpy(np.concatenate(patches))
    with torch.no_grad():
        features = model.visual(pixels, grid_thw=grids, return_dict=True)
        hidden = model(input_ids=ids[None], attention_mask=torch.ones_like(ids)[None], pixel_values=pixels,
                       image_grid_thw=grids, mm_token_type_ids=(ids == IMAGE_TOKEN).int()[None],
                       use_cache=False).last_hidden_state
    save_values("tiny_qwen_image_ids", ids)
    save_values("tiny_qwen_image_features", torch.stack([features.pooler_output, *features.deepstack_features]))
    save_values("tiny_qwen_image_hidden", hidden)
    save_values("tiny_qwen_image_rc", stamp.image_token_rc(ids, grids, IMAGE_TOKEN, m))
    save_values("tiny_qwen_image_views", stamp.image_token_views(ids, grids, IMAGE_TOKEN, m))


def image_tokens():
    """The ids and kept tokens of BLIP-3D's image prompt, with the tokenizer of Qwen3-VL-2B-Instruct."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer
    repo, revision = upstream.blip3d("cond.encoder").QWEN_DEFAULT.split("@")
    path = snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt", "*.jinja"])
    tokenizer = AutoTokenizer.from_pretrained(path)
    with open(os.path.join(path, "chat_template.json"), encoding="utf-8") as f:
        template = json.load(f)["chat_template"]
    structural = prompts.structural_token_ids(tokenizer)
    lines = []
    for grids in ([(2, 3)], [(2, 3), (1, 2), (3, 1)]):
        chat = tokenizer.apply_chat_template([{"role": "user", "content": prompts.image_prompt(len(grids))}],
                                             chat_template=template, tokenize=False, add_generation_prompt=True)
        # The processor repeats the image token for each token of the image.
        for h, w in grids:
            chat = chat.replace(prompts.IMAGE_PAD, "<image>" * (h * w), 1)
        ids = tokenizer(chat.replace("<image>", prompts.IMAGE_PAD))["input_ids"]
        kept = [i for i, t in enumerate(ids) if t not in structural]
        lines.append("\t".join([" ".join(f"{h} {w}" for h, w in grids), " ".join(map(str, ids)),
                                " ".join(map(str, kept))]))
    with open(os.path.join(RESOURCES, "qwen_image_tokens.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("  wrote qwen_image_tokens")


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, ".cache", "tiny")
    os.makedirs(out, exist_ok=True)
    generator = torch.Generator().manual_seed(0)
    framing()
    dino(out, generator)
    qwen(out, generator)
    image_tokens()


if __name__ == "__main__":
    main()
