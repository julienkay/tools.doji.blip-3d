# Generate from a script

`Blip3DPipeline` makes a textured mesh in one call. It runs over many frames, and works in the Editor and in players.

```csharp
using Doji.AI.Blip3D;
using UnityEngine;

public class GenerateObject : MonoBehaviour {

    private async Awaitable Start() {
        var pipeline = new Blip3DPipeline();
        var settings = new GenerationSettings { Seed = 42 };
        using TexturedMesh mesh = await pipeline.GenerateAsync("A weathered brass telescope", settings,
            cancellationToken: destroyCancellationToken);
        await GlbExport.SaveAsync(Application.persistentDataPath + "/telescope.glb", mesh);
    }
}
```

Pass `ConditionImage` objects instead of the prompt to start from pictures. `ConditionImage.FromTexture` makes one from a texture.

Set `StructureReady` and `ShapeReady` to show the object while it is made, and pass an `IProgress<GenerationProgress>` to show the stage and the progress.

`GenerationSettings.Speed = GenerationSpeed.Fast` takes 12 sampling steps in each flow instead of 24. The flows then take about half the time. The other sampler settings stay the same. For pictures, the structure and shape flows then have the released settings of TRELLIS.2. Upstream has not evaluated 12 steps for a prompt, or for the texture flow with guidance.

Run one generation at a time, and dispose the `TexturedMesh` when you no longer need it.
