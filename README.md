# BLIP-3D

Generates textured 3D objects from text or pictures in Unity, in the Editor and at runtime. A port of [BLIP-3D](https://github.com/SalesforceAIResearch/BLIP-3D) to Inference Engine.

[OpenUPM](https://openupm.com/packages/tools.doji.blip-3d/) · [Documentation](https://docs.doji-tech.com/tools.doji.blip-3d/) · [Changelog](tools.doji.blip-3d/CHANGELOG.md) · [Models](https://huggingface.co/julienkay/BLIP-3D-gguf) · [More packages](https://www.doji-tech.com/)

![The BLIP-3D window with a green typewriter that it made from a prompt](docs/images/window.png)

<sub>The Editor window with an object made from the prompt "An old mechanical typewriter with round keys".</sub>

## Installation

<details>
<summary>Install from OpenUPM</summary>

1. In **Edit > Project Settings > Package Manager**, add a scoped registry:
   - Name: `OpenUPM`
   - URL: `https://package.openupm.com`
   - Scope: `tools.doji`
2. In **Window > Package Manager**, open **My Registries** and install **BLIP-3D**.

Or, with the [OpenUPM CLI](https://openupm.com/docs/getting-started-cli.html): `openupm add tools.doji.blip-3d`

</details>

## Usage

Open **Window > AI > BLIP-3D**, describe an object or drop in one to four pictures of it, and choose **Generate**. The object becomes a GLB asset with PBR textures in your project. [Editor window](docs/manual/editor-window.md) explains the options.

The same works from a script, also in a player:

```csharp
using Doji.AI.Blip3D;

var pipeline = new Blip3DPipeline();
using TexturedMesh mesh = await pipeline.GenerateAsync("A weathered brass telescope");
await GlbExport.SaveAsync(Application.persistentDataPath + "/telescope.glb", mesh);
```

[Generate from a script](docs/manual/scripting.md) covers pictures, settings and progress.

[AI Model Hub](https://github.com/julienkay/tools.doji.model-hub) downloads the models the first time. The BLIP-3D models are for non-commercial use only, and their [license terms](https://huggingface.co/julienkay/BLIP-3D-gguf#licenses) apply to what you do with them.

## Development

Open `projects/BLIP-3D` in Unity to work on the package and run its EditMode tests. They compare each stage with the original Python code, on tiny models with random weights. `tools/` holds the scripts that convert the models to GGUF. The [porting plan](internal-docs/porting-plan.md) describes the stages.

## Acknowledgements

- [BLIP-3D](https://github.com/SalesforceAIResearch/BLIP-3D) by Salesforce AI Research, which this package ports.
- [TRELLIS](https://github.com/microsoft/TRELLIS) and [TRELLIS.2](https://github.com/microsoft/TRELLIS.2) by Microsoft, the source of the flow architecture and the decoders.
- [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) and [DINOv3](https://github.com/facebookresearch/dinov3), which read the prompt and the pictures.
- [CuMesh](https://github.com/JeffreyXiang/CuMesh) and [OpenCV](https://github.com/opencv/opencv), which the mesh and texture steps follow.

---

<sub>Made by [Doji Technologies](https://www.doji-tech.com/)</sub>
