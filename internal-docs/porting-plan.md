# Porting plan

How BLIP-3D runs on Inference Engine, what each stage needs, and the order of work. Update this page when a stage lands or a decision changes.

## Upstream

- Weights: [weikaih/BLIP-3D](https://huggingface.co/weikaih/BLIP-3D), CC BY-NC 4.0.
- Code: [SalesforceAIResearch/BLIP-3D](https://github.com/SalesforceAIResearch/BLIP-3D) at `a9a4fa5c7cff5b072eef8af83553d636c07e592d`.
- Decoders and flow architecture: [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) at `75fbf0183001ed9876c8dbb35de6b68552ee08bd` (MIT).
- Frozen decoders: [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) `ckpts/shape_dec_next_dc_f16c32_fp16` and `ckpts/tex_dec_next_dc_f16c32_fp16`; the SS decoder is the TRELLIS (v1) sparse-structure decoder (`ss_dec_conv3d_16l8_fp16` of microsoft/TRELLIS-image-large). Both MIT.
- Encoders: `Qwen/Qwen3-VL-2B-Instruct@89644892e4d85e24eaac8bacfd4f463576704203` (Apache 2.0) and `camenduru/dinov3-vitl16-pretrain-lvd1689m@3c276edd87d6f6e569ff0c4400e086807d0f3881` (DINOv3 License).

Clones of the two repositories are in `.cache/src` (ignored by git).

## Pipeline (512³ cascade)

| Stage | Network | Size | Tokens | Inference Engine work |
|---|---|---|---|---|
| Prompt and image prep | Qwen3-VL processor, chat template | - | - | C#: tokenizer (tools.doji.tokenizers), image resize and patching |
| Qwen hidden states | Qwen3-VL-2B, last hidden layer after the final RMSNorm, no LM head | 2.1B | prompt + 1024 per view | tools.doji.transformers Qwen3 decoder, prefill only; vision tower and mRoPE are new |
| DINO features | DINOv3 ViT-L/16, 512 x 512, final norm skipped, un-affine LayerNorm | 0.3B | 1029 per view | Plain ViT: graph in code with flash attention |
| Connector, one per tower | in_proj 2048 -> 1024, 2 pre-norm blocks with QK LayerNorm, out LayerNorm, plus segment, patch and view codes | 27M | as conditioning | Graph in code; codes in C# |
| Sparse structure flow | TRELLIS.2 SS DiT, 30 blocks, 1536 wide, 12 heads, 3D RoPE, cross attention to the conditioning | 1.3B | 4096 (16³) | Dense DiT: BlockQuant MatMul, flash attention, fused adaLN |
| SS decoder | TRELLIS SS VAE decoder, dense Conv3d, 16³ -> 64³ occupancy | small | dense | Conv3D in Inference Engine; check the dispatch limits |
| Occupancy to coords | 64³ > 0, max-pool to 32³, argwhere | - | - | C# or a compute shader |
| Shape flow | TRELLIS.2 SLat DiT, same blocks as SS, sparse tokens | 1.3B | N voxels at 32³ (a few thousand to tens of thousands) | Same DiT graph with a dynamic token axis and RoPE from the voxel coords |
| Texture flow | Same, input is concat of noise and the normalized shape latent (64 channels) | 1.3B | N | Same graph |
| Shape decoder | TRELLIS.2 FlexiDualGrid sparse U-Net VAE decoder, ConvNeXt blocks, 4 channel-to-spatial upsamplings, 32³ -> 512³ | 0.47B | grows to the surface voxels at 512³ | New: sparse submanifold Conv3d and subdivision |
| Texture decoder | Same family, guided by the shape decoder's subdivisions | similar | same | Same layers |
| Mesh extraction | `o_voxel.convert.flexible_dual_grid_to_mesh` | - | - | C# with Burst |
| Texture bake and GLB | `o_voxel.postprocess.to_glb` (decimate, remesh, UV unwrap, bake) | glTFast `GltfWriter` | - | Done (`TexturedMesh`, `GlbExport`) |

Sampler: rectified flow Euler, `t' = r t / (1 + (r - 1) t)`, CFG inside an interval with rescale (`blip3d/infer/schedule.py`). Presets in `blip3d/infer/presets.py`: 24 steps per stage for image and text input.

The 1024³ cascade continues after the shape flow of the 512³ cascade:

1. `ShapeDecoder.UpsampleAsync` runs the shape decoder without its last level and gives the voxels of the surface at 64³.
2. The shape flow of `shape_1024_ema` samples a new latent on these voxels, and the texture flow of `tex_1024_ema` a texture latent (1.3B parameters each).
3. The same decoders turn the latents into voxels at 1024³.

For a single picture, both flows take DINOv3 features of the picture at 1024 pixels (`ConditionEncoder.EncodeImageForCascadeAsync`). Text and several pictures use one conditioning for all stages.

## What the checkpoints hold

Header reads (HTTP range, no download) show bfloat16 tensors only:

- `ss_ema/model.safetensors` (2.6 GB): `ss_flow.*` 1.3B, `diffusion_connector.*` 27M, `dino_view_embed`, `repa_projector.*` (training only, skip), `rope_phases` (complex64, rebuilt in code).
- `shape_ema/model.safetensors` (8.7 GB): `shape_slat_512.*` 1.3B (the trained tower), `diffusion_connector.*`, `dino_view_embed`, and `trellis_decoders.*`: copies of the TRELLIS.2 shape and texture flows (2 x 1.3B, not used by the cascade) and `trellis_decoders.sc_vae_decoder.*` 0.47B (the shape decoder).
- `tex_ema` is laid out like `shape_ema`.

So the converter reads only the needed tensors through range requests. The full files never need to be on disk.

## Weights: GGUF, as small as possible

- One GGUF file per network, made by `tooling/` scripts from range reads of the upstream safetensors.
- DiT linear weights (k = 1536, 1024 or 8192, all multiples of 256): try Q4_K first, then Q3_K and Q2_K. Choose the smallest type whose output passes the quality check below. The shape towers use Q8_0: Q4_K takes the same time per step and moves the latent too far (see "Speed and VRAM"). The sparse structure and texture towers use Q4_K. Keep F16 for norms, modulation biases, the input and output layers and the timestep MLP.
- Qwen3-VL-2B: use an existing GGUF (Q4_K_M or smaller) if its tensors match; only the hidden states are needed, so drop the LM head.
- DINOv3 and the decoders: Q8_0 for the linear and conv weights first. A 3³ sparse conv is a matmul with k = 27 x C_in, so BlockQuant applies.
- Published to a Doji Hugging Face repository and listed in `model-hub-manifest.json`. The package reads each file with `Hub.GetFilePathAsync` and builds the graph with `ExternalWeights`. Model Hub downloads the files the first time and later updates.

Quality check for a quant type: same seed, same conditioning; compare the flow velocity with the bfloat16 reference at fixed `t` (relative error), then the end result (occupancy IoU for SS, Chamfer distance of the decoded mesh). Record the numbers in `internal-docs/validation.md`.

## Speed and VRAM

- Load one stage at a time: encoders, then SS, then shape, then texture, then decoders. Release each worker before the next. Peak VRAM is then one flow (about 0.75 GB for a tower in Q4_K, 1.4 GB for the shape tower in Q8_0) plus activations.
- Self attention (4096 or N tokens) and cross attention (about 1000 to 5000 conditioning tokens) compute with int8 queries, keys and values: `ModelOptimizations.IntegerAttention` of sentis-utils, for heads of 128 channels. The cross attention K and V of the conditioning are computed in each step. Keeping them for a stage would take about 1.4 GB of VRAM and save little time.
- CFG: run the conditional and unconditional passes as a batch of 2 only inside the guidance interval; outside, one pass. Above 8192 voxels (`Tower.MaxPairVoxels`) the two passes run one after the other, which takes half the memory for the activations.
- TRELLIS.2 uses LayerNorm without affine plus shared adaLN modulation: `Fused.GatedAddLayerNorm` of sentis-utils adds each sublayer to the residual stream and runs the next modulated norm in one layer. `Attention.ProjectedHeads` makes the queries, keys and values from `to_qkv` in one layer each: bias, split, QK norm, RoPE and transpose.
- `ModelRunner` sends a run to the GPU in parts and lets at most two parts wait there. A long queue of steps once ended in a GPU reset (887a0006) during the shape stage. The limit did not end the resets: on 2026-12-19, 2 of 13 Editor processes that started a generation from a prompt lost the GPU in the first two steps of the structure flow (Unity 6000.6.4f1, Direct3D 12, RTX 3060, driver 610.74). The last parts before the second reset took about 100 ms each, so one dispatch hung; the queue was not too long. 24 processes with `-force-d3d12-debug` or `-force-d3d12-nvidia-aftermath` had no reset. The cause is not known.
- Windows resets the GPU when one submission runs for about 2 seconds. At 64³ a single layer can take that long, so sentis-utils splits integer attention and sparse convolutions over several submissions, and a part of `ModelRunner` can be a single layer. The shape decoder stopped with a reset (887a0006) at 1024³ before the sparse convolutions were split.
- `SparseDecoder` runs all voxels at once until a level would have a tensor above 1.5 GiB. From there it runs the remaining levels on one `VoxelTile` after the other. A tile holds a margin as wide as the remaining convolutions reach, and the margin shrinks from level to level. The output is the same as that of the whole run, bit for bit (`TinyShapeDecoderTest.Tiles_GiveTheOutputOfTheWhole`). Each level gives its buffers back after a tile, because the next tile has another size.
- Sparse conv: `SparseConv` of sentis-utils, an implicit GEMM that reads the neighbours through a map built once per resolution level on the GPU. The shape decoder reaches hundreds of thousands of voxels at 512³ (357336 for the test chair) without a dispatch warning.

Time of the shape flow with 6157 voxels and 1948 conditioning tokens, random inputs, Q4_K (2026-12-19, RTX 3060 12 GB, Direct3D 12, Unity 6000.6.4f1):

| | Guided step (batch 2) | Step without guidance |
|---|---|---|
| Float32 attention, separate layers | 9.9 s | 5.0 s |
| Integer attention, `ProjectedHeads`, bounded queue | 4.1 s | 2.1 s |

The shape stage of the typewriter picture went from 204 s to 88 s and the texture stage from 165 s to 73 s (24 steps, with the upload). These stages ran with Q4_K towers. A Q8_0 file takes the same time per step as Q4_K. The shape flow above peaks at 3.7 GB of VRAM above idle with Q8_0 and 3.0 GB with Q4_K (`nvidia-smi`, one run each). The shape tower is therefore Q8_0.

Error of the shape flow on the typewriter picture, against Q8_0 weights with float32 arithmetic (`RealFlowTest`). The velocity is the conditional one at t = 0.95, 0.7 and 0.3. The latent is the result of 24 steps from the same voxels and noise:

| Weights | Attention | Velocity | Latent |
|---|---|---|---|
| Q8_0 | float32 | 1.1 %, 0.7 %, 1.1 % | (reference) |
| Q8_0 | int8 scores | 1.2 %, 0.8 %, 1.3 % | 24 % |
| Q4_K | float32 | 12.5 %, 8.2 %, 7.0 % | 99 % |
| Q4_K | int8 scores | 12.8 %, 8.4 %, 7.1 % | 99 % |

The velocities of all rows use integer matmuls; the latent reference does not. Guidance amplifies the error, so Q4_K weights give another typewriter than Q8_0 from the same noise. Integer attention adds little to that. One sample of each was inspected: the Q4_K sample with integer attention had a broken corner that the others did not have.

The table is from before the values of the attention were int8, too. With int8 values, the velocity of the Q8_0 weights differs by 1.2 %, 0.8 % and 1.3 %. The latents of both kernels against float32, sampled in one process from the same noise:

| Noise | int8 scores, float32 values | int8 scores and values |
|---|---|---|
| Seed 1 | 28 % | 31 % |
| Seed 2 | 26 % | 27 % |

The decoded meshes were inspected: with seed 2, the mesh of each kernel had an opening in the back, in different places. Compare latents only within one run of a test: the float32 sample changed between two versions of the code, and the cause was not looked for.

The same comparison for the texture stage, on the shape of the typewriter picture (`RealFlowTest.TextureLatents_OfEachVariant`, one sample each). The color column is the mean absolute difference of red, green and blue, which go from 0 to 1:

| Weights | Attention | Noise | Latent | Color | Metallic | Roughness |
|---|---|---|---|---|---|---|
| Q8_0 | float32 | same | (reference) | | | |
| Q8_0 | int8 scores | same | 4 % | 0.006 | 0.003 | 0.005 |
| Q4_K | int8 scores | same | 25 % | 0.035 | 0.038 | 0.022 |
| Q8_0 | int8 scores | other | 95 % | 0.095 | 0.191 | 0.088 |

Q4_K gives nearly the same texture as Q8_0 here: the colors and parts match, and the wear marks differ. Other noise changes far more. The texture tower therefore stays in Q4_K.

The whole pipeline on the typewriter picture at 512³ (`RealImageTest.Pipeline_TimeOfEachStage`, seed 42, models of AI Model Hub). One process and one run per speed, 2026-12-20, RTX 3060 12 GB, Direct3D 12, Unity 6000.6.4f1. Each stage includes the load and upload of its models; Shape and Texture include their decoders:

| Speed | Input | Structure | Shape | Texture | Mesh | Total |
|---|---|---|---|---|---|---|
| Standard (24 steps) | 7.2 s | 45.7 s | 67.2 s | 60.0 s | 39.0 s | 219 s |
| Fast (12 steps) | 6.7 s | 24.9 s | 44.2 s | 30.8 s | 48.3 s | 155 s |

The Mesh step runs on the CPU and varies from run to run.

Fast on 2026-12-21, same test, one run: input 6.3 s, structure 25.9 s, shape 42.5 s, texture 40.8 s, mesh 3.4 s, total 119 s. The texture flow has guidance now (see "The metal robot"), and most mesh steps run beside it.

The steps of the Mesh step on the cached voxels of the typewriter (`RealMeshTest`, Burst with synchronous compilation, 2026-12-21): extract 1.6 s, remesh 7.0 s, simplify 13.1 s, unwrap 7.6 s, bake 6.7 s. `SimplifyBenchmark` times the simplifier alone on the remeshed shell (8.0M faces, 117 steps): 21.1 to 21.6 s before its two shortcuts (see `MeshSimplifier`), 13.1 to 13.7 s after, with the same mesh bit for bit. Rejected: counting sort and compaction with parallel jobs (atomic counts, chunked scans) took 13.8 s against 12.2 s, because one core streams through the arrays faster than eight threads with atomics and scattered writes.

Changes beyond upstream (2026-12-21, typewriter, D3D12):

- Extract, remesh, simplify and unwrap run while the texture flow runs on the GPU; only the bake waits for the texture. Texture and Mesh stages: 99.0 s before, 72.9 s after (texture flow +5.8 s, Mesh 39.0 s to 7.1 s). The geometry steps are now hidden behind the texture flow in Standard, Fast and High, so making them faster no longer shortens a generation from the pipeline.
- `InnerShellRemoval` drops the inward-facing parts of the shell (output change): 8.0M to 6.1M faces, simplify 13.1 s to 9.2 s. Against 2M points on the full-detail surface (`mesh_quality` script: Chamfer both ways in per mille of the diagonal), mesh to surface mean 1.494 before, 1.472 after; surface to mesh p99 3.38 before, 4.60 after, from internal walls of the decoded mesh that only the inner shells covered. Renders are the same.
- The bake searches with a limit of 2 voxels first: bands 4.2 s to 1.2 s, the same bits.
- xatlas already unwraps the 1763 clusters side by side. The long pole is the largest cluster (36,832 faces, one chart): 2.8 s alone.
- Rejected: the shell on a grid of half the resolution. Remesh 6.8 s to 1.8 s and simplify 9.2 s to 2.0 s, but mesh to surface mean 1.47 to 2.68 and surface to mesh p99 4.7 to 12.6; thin parts get visibly thicker.
- Rejected: stopping the Telea march at distance 8 (exact for nearer texels). The inpaint stays at 1.45 s, so the far texels are not its cost.

### Where the flow time goes (2026-12-21)

One pass of the flows, batch 2, with a wait after each layer: `BlockQuantMatMul` 51 % (shape flow, Q8_0, 6157 voxels) and 60 % (sparse structure flow, Q4_K); `ScaledDotProductAttention` 34 % and 21 %; norms, projected heads, GELU and slices the rest. A batch of 2 takes twice the time of a batch of 1, so the guided pair already shares nothing more. The GPU is busy 94 to 98 % of each flow.

Probes of the sentis-utils kernels at the flow shapes (untracked benchmarks `TiledBench` and `AttnBench` in `projects/SentisUtils/Assets/Editor/Probe` of sentis-utils):

- The dp4a matmul runs at 15 to 16 TOPS. Without its global loads it reaches 18.5 to 20.8, without the barriers too about the same: the loads cost a quarter, the integer products are near the peak. Rejected, both slower with the same bits: a register prefetch of the next chunk (12.5 to 14.9 TOPS, more registers) and an int-to-float conversion by adding to the bits of 1.5 · 2²³ (the extra integer add competes with dp4a).
- The integer attention: 30 ms for the self-attention of the shape flow. Without the QK products 21 ms, without the PV products 21 ms, without the global loads 29 ms, without exp 30 ms. The products run at about 24 TOPS; the softmax, rounding, rescale and barriers take the other third.
- So kernel work can give at most about 10 to 20 % of the flow time.

### Samplers with fewer passes (2026-12-21, probe)

The shape stage on the cached typewriter inputs (`typewriter.flow`, 6157 voxels), the same noise, the steps on the CPU in double. The latent is a poor measure: Euler with 24 and with 48 steps differ by 0.45 (relative RMS), and so does every variant, because the guided flow ends on another valid sample after any small change. The Chamfer distance between the decoded meshes does not separate the variants either (1.7 to 2.3 per mille of the diagonal, 24 against 48 steps 1.75). The surface area does: 24 and 48 steps give the same area, fewer steps give more area, a rougher surface.

| Sampler | Batch rows | Area against 48 steps |
|---|---|---|
| Euler 24 (Standard) | 41 | 0.996 |
| Euler 24, the guidance of the step before on every other guided step | 33 | 1.057 |
| Euler 16 | 27 | 1.066 |
| DPM-Solver++(2M) 12 | 21 | 1.039 |
| Adams-Bashforth 2 12 | 21 | 1.049 |
| Euler 12 (Fast) | 21 | 1.112 |
| Euler, AB2 or DPM++(2M) 8 | 14 | 1.115 to 1.120 |
| DPM++(2M) 20 | 34 | 0.999 |
| DPM++(2M) 16 | 27 | 1.067 |
| DPM++(2M) 16, the guidance reused as above | 22 | 1.060 |
| DPM++(2M) 10 | 17 | 1.142 |

DPM++(2M) restarts at the end of the guidance interval, where the velocity jumps. The area is not monotonic in the steps (DPM++(2M) 12 below 16), so it also varies from sample to sample by a few per cent: one seed does not rank these samplers. What holds: 8 to 10 steps are rough with every sampler, 20 to 24 steps reach the area of 48, and reusing the guidance costs about as much as dropping the same passes. All renders look like valid typewriters; they differ as different seeds do. Not done yet: several seeds and pictures (the area per sample, or a better measure of roughness), the sparse structure and texture stages, and the sampler in `FlowEulerSampler`. The probe is `internal-docs/probes/SamplerProbeTest.cs.txt`: copy it to `Tests/Editor` as a `.cs` file to run it.

### The metal robot (2026-12-21, probe)

With seed 42, a picture of a white robot gave a white shell with the standard speed and bare metal with the fast one. The noise decides this, not the preset. The share of metal below is the voxels with metallic above 0.5, seen from the front and the back:

| Shape and texture noise | Standard shape | Fast shape |
|---|---|---|
| Pipeline seed 42 | 28 % | 98 % |
| Pipeline seeds 1, 2, 3, 4 | 31, 97, 25, 43 % | 33, 50, 24, 39 % |
| Seed 42, other texture noise (1, 2, 3) | 100, 40, 28 % | 98, 50 % and not run |

Texture stage: `ImageTexture` with 12 steps. On the standard shape of seed 42 it agrees with the 24 steps to one percentage point for each of the four noises, and 24 steps give metal with noise 1, too. The two speeds find different numbers of voxels for one seed (4751 and 4773), so they draw different texture noise.

Without guidance, the blue rings of the eyes are gone for some noises where guidance keeps them. The number of steps makes no such difference. `FastImageTexture` was blip3d's `RELEASED_TEX`, which has no guidance. It is now `ImageTexture` with 12 steps, 17 passes instead of 12.

One seed does not give the same object twice: the commit bcae0ce, run again, gave other materials than its file from the day before (brightness 208 against 159 at the same points, metallic 158 against 191). So compare presets over several seeds, never on one pair of files. The textures of the GLB files match the decoded voxels in brightness, metallic and roughness, in projects with linear and with gamma color space. The probe is `internal-docs/probes/TexturePresetProbeTest.cs.txt`.

The 1024³ stages on the typewriter picture (`RealCascadeTest.Picture_GivesA1024Mesh`), with 29780 voxels at 64³ and 5027 conditioning tokens. One run per stage, 2026-12-19, RTX 3060 12 GB, Direct3D 12, Unity 6000.6.4f1. VRAM is the peak of `nvidia-smi` above idle, one value for both flows and one for both decoders:

| Stage | Time | VRAM |
|---|---|---|
| Shape flow, Q8_0, 24 steps | 17.6 min | 5.5 GB |
| Texture flow, Q4_K, 24 steps | 14.4 min | |
| Shape decoder, float16, 9925448 voxels | 69 s | 6.0 GB |
| Texture decoder, float16 | 61 s | |
| Mesh, remesh, simplify, unwrap, bake (CPU) | 121 s | |

The flow times are from before the values of the attention were int8, too. A guided step is two passes, and took about 51 s. One pass of the shape flow on the sampled latent mixed with noise (`RealCascadeTest.Attention_OfEachKernel`, same machine and date, the mean of t = 0.95, 0.7 and 0.3):

| Attention | 14890 voxels | 29780 voxels |
|---|---|---|
| Float32 | 20.6 s | not run |
| int8 scores, float32 values | 8.4 s | 25.7 s |
| int8 scores and values | 5.9 s | 17.0 s |

Both flows have not been sampled again with the last kernel. Against float32 attention, the velocity at 14890 voxels differs by 0.6 %, 0.7 % and 1.3 % with float32 values and by 0.7 %, 0.8 % and 1.3 % with int8 values. The time of the attention grows with the square of the voxels. The upsampling from 6151 voxels at 32³ took 14 s with the upload of the weights.

## Order of work

1. Converter: range reads to GGUF for the SS flow and its connector. Python reference for one velocity call with fixed inputs, saved as fixtures (needs a CUDA PyTorch with TRELLIS.2's flow modules only; no sparse-conv extension for this step).
2. SS flow graph in C#, parity test against the fixtures.
3. SS decoder and occupancy to coords. First visible result: a voxel preview of the structure. Done: `SparseStructureDecoder` (tools/convert_ss_decoder.py, float16 convolutions, about 148 MB) gives the logits at 64³ and their max pool to 32³; `VoxelGrid` holds the occupied cells and builds a mesh of the outer faces. The channel LayerNorm is two ReduceMeans over the channel axis: Inference Engine's LayerNormalization skips its dispatch above 65535 rows, and 64³ has 262144. Until the conditioning encoders exist, the real flow runs on random conditioning, so its structures mean nothing yet; `RealSparseStructureTest.Sample_IsFinite` writes the voxels of its sample to .cache/real as OBJ and PNG.
4. Shape and texture flows (same graph, sparse tokens).
   The shape flow is done: TRELLIS.2's `SLatFlowModel` has no sparse convolutions, only a linear input, the blocks of the sparse structure flow with full attention over the voxels of one sample, and a linear output. `TowerGguf.BuildStructuredLatentFlow` takes the voxel features (1, N, C) and their coordinates (N, 3), and builds the RoPE angles in the graph as the product of the coordinates with a table of the frequencies. `Tower.SampleShapeAsync` is blip3d's `sample_shape`, with the population std of `guided`. The guidance interval is compared in double, as blip3d does: on the 24-step grid with a shift of 3, step 16 is at t = 0.6000000000000001, which is guided. `TinyShapeTest` checks it against the upstream code (tools/tiny_pipelines/make_tiny_shape.py, which replaces only the xformers attention kernel by torch on the CPU). The texture flow is the same graph with the shape latent concatenated to its input.
   The texture flow is done: for the texture tower, `BuildStructuredLatentFlow` takes the noisy texture latent `x` and the shape latent `shape` and concatenates them before the input layer. `Tower.SampleTextureAsync` is blip3d's `sample_tex` with `TEXT_TEX` or `IMAGE_TEX` (`StageParams.TextTexture`, `ImageTexture`). blip3d normalizes the raw shape latent again with the texture flow's `shape_slat_normalization`, which equals the shape flow's `normalization`, so the shape flow's output goes in as it is. `TinyTextureTest` checks the velocity and the sampler (tools/tiny_pipelines/make_tiny_tex.py). The tower is 774 MB in Q4_K.
5. Sparse conv layer in sentis-utils, then the shape decoder and FlexiDualGrid mesh extraction. First mesh.
   Done. `SparseConv` of sentis-utils builds the neighbour map of a set of voxels with a GPU hash table and runs the 3 x 3 x 3 submanifold convolution as an implicit GEMM, with flex_gemm's weight layout and offset order. `ShapeDecoder` runs one graph per resolution level (tools/convert_shape_decoder.py, float16, 948 MB, with the latent statistics of the shape flow): which children of a voxel exist is known only after its level runs, so the CPU reads the subdivision logits, makes the voxels of the next level in the order of `SparseChannel2Spatial`, and the next graph gathers their channels from the split convolution. The LayerNorms are `Fused.GroupNorm` with one group, because Inference Engine's LayerNormalization skips its dispatch above 65535 rows. `FlexibleDualGrid` is o_voxel's `flexible_dual_grid_to_mesh` on the CPU, without hole filling. `TinyShapeDecoderTest` checks the subdivisions, the output and the mesh against the upstream code (tools/tiny_pipelines/make_tiny_shape_dec.py, with torch stand-ins for flex_gemm and o_voxel's hash map). "a red chair" gives a chair mesh at 512³ (`RealShapeTest`).
   The sparse convolutions and linear layers read the decoder's float16 or Q8_0 blocks as they are (`SparseConv.Submanifold3x3x3` with a packed weight, `BlockQuant.MatMul`), with no float32 copy. `tools/convert_shape_decoder.py --type q8_0` writes a file of about half the float16 size. On the chair of RealShapeTest it keeps 99.9 % of the voxels and 99.8 % of the intersected edges of the float16 decoder, and moves the dual vertices by 0.005 voxel on average. The tiny test runs a float32 file and a float16 file with the same values against one reference.
   `HoleFilling` is CuMesh's `fill_holes`, a step of the GLB post-process (step 8).
6. Texture decoder, vertex colours and PBR attributes on the mesh.
   Done. The texture decoder (`tex_dec_next_dc_f16c32_fp16`, `tools/convert_shape_decoder.py --decoder tex`, 948 MB in float16 or 504 MB in Q8_0) has the levels of the shape decoder without `to_subdiv`: it follows the shape decoder's subdivisions, as blip3d's `decode` passes `guide_subs`. `SparseDecoder` runs the levels of both; `ShapeVoxels.Subdivisions` keeps the voxels of each level for `TextureDecoder`. Its output (base color, metallic, roughness, alpha, times 0.5 plus 0.5) is on the voxels of the shape decoder, in the same order. Each mesh vertex is the dual vertex of one voxel, so `FlexibleDualGrid.ToMesh(shape, texture)` gives each vertex the attributes of its voxel: base color and alpha as the vertex color, metallic and roughness as TEXCOORD1. blip3d's GLB export samples the voxel grid at the surface and bakes a texture instead, as `TexturedMesh` does (step 8). `TinyTextureDecoderTest` checks the decoder against upstream. On the chair of RealShapeTest the Q8_0 decoder differs from the float16 one by 0.003 on average.
7. Conditioning: DINOv3 (image input), then Qwen3-VL (text and image input). Done.
   Text input is done: `QwenEncoder` runs the language model of `Qwen/Qwen3-VL-2B-Instruct-GGUF` (Q4_K_M by default) through `LlamaGguf.HiddenStates` of tools.doji.transformers, with blip3d's prompt templates, chat text and structural-token filter. `QwenEncoderTokensTest` checks the token ids and the kept tokens against blip3d with the processor of Qwen3-VL-2B-Instruct (tools/make_qwen_tokens.py). The layers themselves are checked against transformers by the FLUX.3 tests of tools.doji.diffusers. "a red chair" through the encoder, the SS tower and its decoder gives a chair (`RealQwenEncoderTest`).
   Image input is done for one to four views. `ConditionEncoder` is blip3d's `CondEncoder`: it runs DINOv3, the vision tower and the language model one after the other, and each leaves the GPU before the next one starts.

   | Part | Here | Check |
   | --- | --- | --- |
   | Crop, black background, resize | `ConditionImage`, `ImageResize` (Pillow's 8-bit bicubic and Lanczos filters as Burst jobs) | `ConditionImageTest`: the same bytes as Pillow |
   | DINOv3 tokens | `DinoEncoder`, `VisionGguf.BuildDino` (tools/convert_dino.py) | `TinyVisionTest`, and `RealImageTest` against the float32 weights in transformers (tools/make_dino_reference.py) |
   | Vision tower of Qwen3-VL | `QwenVisionEncoder`, `VisionGguf.BuildQwen`, on the `mmproj` file of `Qwen/Qwen3-VL-2B-Instruct-GGUF` | `TinyVisionTest` |
   | Language model with images | `QwenEncoder.EncodeImagesAsync`, `LlamaGguf.VisionInputs` of tools.doji.transformers (DeepStack, multimodal RoPE) | `TinyVisionTest`; `QwenImageTokensTest` for the ids and the kept tokens |

   The patch embeddings are matrix products on patches that the CPU cuts, not convolutions. One language graph serves text and images: for text, the image features are a single row of zeros.

   One difference from upstream: a single picture of more than 1024 x 1024 pixels shrinks to that size for Qwen3-VL (`MaxPixels` in `QwenVisionEncoder`). Upstream has no limit there, so the number of tokens, and the VRAM, would grow with the picture.

   The files are Q4_K_M for the language model and Q8_0 for DINOv3 and the vision tower. On the test picture, the voxels of the sparse structure stage have this intersection over union with those from the Q8_0 language model and Q8_0 DINOv3 (`RealImageTest.SmallerEncoders_GiveNearlyTheSameVoxels`):

   | Language model | DINOv3 | Intersection over union |
   | --- | --- | --- |
   | Q4_K_M | Q8_0 | 0.976 |
   | Q8_0 | Q4_K | 0.771 |
   | Q4_K_M | Q4_K | 0.796 |

   `RealImageTest` runs a picture through the whole cascade to a GLB file. No output of upstream on a real picture was compared: the checks against upstream use tiny random models, and DINOv3 with its real weights.
8. Texture baking and GLB export, the 1024³ cascade, Samples, docs.
   GLB export is done, with the post-process of o_voxel's `to_glb` and blip3d's `_export_glb_split`. `TexturedMesh.CreateAsync` runs these steps as Burst jobs on the CPU, with the parameters of upstream:

   | Step | Upstream | Here |
   | --- | --- | --- |
   | Mesh of the voxels | `flexible_dual_grid_to_mesh` | `FlexibleDualGrid` |
   | Fill holes shorter than 0.03, twice (in `decode` and in `to_glb`) | CuMesh `fill_holes` | `HoleFilling` |
   | Closest point on the mesh | cuBVH | `TriangleBvh` |
   | Closed shell one voxel around the mesh | CuMesh `remesh_narrow_band_dc` | `NarrowBandRemesher` |
   | At most 200,000 faces | CuMesh `simplify` | `MeshSimplifier` |
   | Charts, UV atlas, normals | CuMesh `uv_unwrap` with xatlas | `ChartClustering`, `UnwrappedMesh`, tools.doji.xatlas |
   | 2048² textures | nvdiffrast, flex_gemm `grid_sample_3d` | `TextureBaker` |
   | Fill the empty texels | `cv2.inpaint`, Telea | `TeleaInpaint` |

   `PostProcessTest` checks them against tools/make_postprocess_reference.py, a NumPy version of the CUDA kernels, and against OpenCV. The result does not match a GLB of upstream bit by bit: the CUDA kernels add floats in a varying order, so upstream's own runs differ too. The textures are PNG, not WebP.

   `GlbExport.SaveAsync(path, mesh)` still writes the full-detail mesh of `FlexibleDualGrid.ToMesh` with vertex colors (`COLOR_0`) and the mean metallic and roughness. Its materials are double-sided, because that mesh has holes. `ToMesh` and `TexturedMesh` give Unity's axes, (x, y, z) of TRELLIS as (-x, z, -y) (`Axes`), which glTFast writes as TRELLIS.2's GLB axes (x, z, -y); `VoxelGrid.ToMesh` uses the same map. The map is a mirror, so each of them reverses the corners of the triangles for Unity's front side. The quads of the flexible dual grid have no consistent winding, so `FlexibleDualGrid.Orient` turns the faces of each connected part to one winding facing out, as trimesh's `fix_normals`. The remeshed shell has one winding by construction.

   The 1024³ cascade is done. The towers come from tools/fetch_tower.py and tools/convert_tower.py (`shape_1024` in Q8_0, 1.4 GB; `tex_1024` in Q4_K, 774 MB). `TinyShapeDecoderTest` checks the upsampled voxels and the tiles, the first against the upstream code. The 1024³ towers have the graph of the 512³ ones, so no tiny model of their own checks them. The only real picture that went through is the typewriter, and its GLB was inspected by eye. Samples are open.

9. Editor window. Done: `Blip3DWindow` (`Window > AI > BLIP-3D`).
   `Blip3DPipeline` runs all stages in one call, frees the models of each stage before the next, and can be cancelled between the parts of a model. The mesh steps wait for their jobs over frames (`JobWait`); only the atlas of tools.doji.xatlas still blocks the main thread. `GenerationSession` owns the run, so closing the window does not stop it, and locks script reloads until the end. `ObjectRenderer` draws the view with its own shader, so that it looks the same in every render pipeline. `WindowTest.Screenshots` writes each state of the window to .cache/window, and `WindowTest.Session_MakesAnAsset` runs the real models of AI Model Hub through the window.

   The GGUF files are in [julienkay/BLIP-3D-gguf](https://huggingface.co/julienkay/BLIP-3D-gguf). `tools/upload_models.py` uploads them with the model card of tools/model_card and the licenses, and prints the revision to pin in `model-hub-manifest.json`. Files in .cache/gguf come first in the tests, so a new conversion can be tried there. The scripts in tools/ download the checkpoints again when a conversion needs them.

## Licenses

The BLIP-3D weights are CC BY-NC 4.0, and DINOv3 has its own license. The package code is MIT. The README and the model card must say that the models are for non-commercial use.
