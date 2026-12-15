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

The tests of [tools.doji.blip-3d](https://github.com/julienkay/tools.doji.blip-3d) use them.
`tools/tiny_pipelines/make_tiny_ss.py` in that repository makes them.
