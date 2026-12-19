---
license: mit
tags:
- gguf
- blip-3d
- trellis2
- tiny-random
---
# Tiny random BLIP-3D sparse structure tower

Random weights, for tests only. The structures they make are noise. The files have the layout of the BLIP-3D GGUF
files of `julienkay/BLIP-3D-gguf`.

- `tiny_blip3d_ss.gguf`: a tiny random sparse structure tower: a TRELLIS.2 `SparseStructureFlowModel` (`flow.*`), the
  BLIP-3D conditioning connector (`connector.*`) and the view codes (`views.table`), with the tensor names of
  `Blip3DTower`.
- `tiny_blip3d_ss_q8_0.gguf`: the same file with the linear weights in Q8_0.
- `tiny_blip3d_shape.gguf`: a tiny random shape tower: a TRELLIS.2 `SLatFlowModel` (`flow.*`), the connector and the
  view codes, with the tensor names of `Blip3DTower`.
- `tiny_blip3d_tex.gguf`: a tiny random texture tower, laid out as the shape tower. Its flow reads the noisy texture
  latent and the shape latent of the same voxels, one after the other.
- `tiny_trellis_ss_dec.gguf`: a tiny random TRELLIS `SparseStructureDecoder` (channels 32, 16, 8), the decoder
  that turns the sparse structure latent into an occupancy grid, with the convolutions of the blocks in float16 as
  in `ss_dec_conv3d_16l8_fp16` of `microsoft/TRELLIS-image-large`.
- `tiny_trellis2_shape_dec.gguf`: a tiny random TRELLIS.2 shape decoder (a `SparseUnetVaeDecoder` of 4 levels, channels
  32, 16, 16, 8), with the tensor names of `shape_dec_next_dc_f16c32_fp16` of `microsoft/TRELLIS.2-4B` and random
  latent statistics (`latent_mean`, `latent_std`), in float32.
- `tiny_trellis2_shape_dec_f16.gguf`: the same decoder with its matrices and convolutions in float16, as the real
  checkpoint. The float32 file holds the same values.
- `tiny_trellis2_tex_dec_f16.gguf`: a tiny random TRELLIS.2 texture decoder, a `SparseUnetVaeDecoder` with the levels
  of the shape decoder that takes its subdivisions from it, with 6 outputs (base color, metallic, roughness, alpha), in
  float16 as `tex_dec_next_dc_f16c32_fp16`.
- `tiny_dinov3.gguf`: a tiny random DINOv3 vision transformer, laid out as the file of `tools/convert_dino.py`.
- `tiny_qwen3vl.gguf` and `tiny_mmproj_qwen3vl.gguf`: the language model and the vision tower of a tiny random
  Qwen3-VL, with the tensor names of llama.cpp. The language model has no tokenizer.

The tests of [tools.doji.blip-3d](https://github.com/julienkay/tools.doji.blip-3d) use them.
`tools/tiny_pipelines/make_tiny_ss.py`, `make_tiny_shape.py`, `make_tiny_ss_dec.py`,
`make_tiny_shape_dec.py` and `make_tiny_vision.py` in that repository make them.
