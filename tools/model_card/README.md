---
license: other
license_name: cc-by-nc-4.0-and-dinov3
license_link: https://huggingface.co/julienkay/BLIP-3D-gguf/blob/main/README.md#licenses
base_model:
- weikaih/BLIP-3D
pipeline_tag: image-to-3d
tags:
- unity
- unity-inference-engine
- gguf
- blip-3d
- text-to-3d
- image-to-3d
- multi-view-to-3d
- dinov3
---

# BLIP-3D (GGUF, for Unity)

This is an unofficial conversion of [BLIP-3D](https://huggingface.co/weikaih/BLIP-3D) by Salesforce AI Research, which makes textured 3D objects from text or pictures. The files run in Unity on [Inference Engine](https://docs.unity3d.com/Packages/com.unity.ai.inference@latest) with the package `tools.doji.blip-3d`. The weights are quantized and stored as GGUF, one file per network. Their tensor names and architectures are those of this package, so other GGUF programs can't run them.

The original license terms apply. **The BLIP-3D weights are for non-commercial use only.** See [Licenses](#licenses).

## Files

| File | Network | Size |
| --- | --- | --- |
@FILES@

A 512³ generation needs @STANDARD@ GiB of these files. The 1024³ flows add @HIGH@ GiB. The text encoder is not in this repository: the package reads it from [Qwen/Qwen3-VL-2B-Instruct-GGUF](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF).

## How the files were made

- **Flows:** from `weikaih/BLIP-3D` at `c91f200`. Each file holds one flow and the connector that conditions it. The linear weights of the transformer blocks are Q4_K, or Q8_0 for the shape flows. The other linear weights are Q8_0. Norms, biases and the input and output layers are float32.
- **Sparse structure decoder:** from [microsoft/TRELLIS-image-large](https://huggingface.co/microsoft/TRELLIS-image-large) at `25e0d31`, in its original float16 and float32.
- **Shape and texture decoders:** from [microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/TRELLIS.2-4B) at `af44b45`. The matrices and convolutions whose rows are a multiple of 32 values are Q8_0.
- **DINOv3 ViT-L/16:** from a [copy](https://huggingface.co/camenduru/dinov3-vitl16-pretrain-lvd1689m) of [facebook/dinov3-vitl16-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m). The query, key and value weights of each block are one Q8_0 matrix. The final norm and the mask token are left out, because BLIP-3D does not use them.

## Licenses

| Files | License |
| --- | --- |
| `blip3d_*.gguf` | [CC BY-NC 4.0](LICENSE-BLIP-3D.txt), Copyright (c) 2026 Salesforce, Inc. |
| `dinov3_*.gguf` | [DINOv3 License](LICENSE-DINOv3.md), Meta |
| `trellis_*.gguf`, `trellis2_*.gguf` | [MIT](LICENSE-TRELLIS.txt), Copyright (c) Microsoft Corporation |

## Usage

The package downloads the files through [AI Model Hub](https://github.com/julienkay/tools.doji.model-hub) the first time. Open `Window > AI > BLIP-3D`, or generate from a script:

```csharp
using Doji.AI.Blip3D;
using UnityEngine;

public class GenerateObject : MonoBehaviour {

    private async Awaitable Start() {
        var pipeline = new Blip3DPipeline();
        using TexturedMesh mesh = await pipeline.GenerateAsync("A weathered brass telescope");
        await GlbExport.SaveAsync(Application.persistentDataPath + "/telescope.glb", mesh);
    }
}
```
