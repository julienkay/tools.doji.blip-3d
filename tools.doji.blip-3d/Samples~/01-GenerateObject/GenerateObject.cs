using System;
using System.IO;
using GLTFast;
using UnityEngine;

namespace Doji.AI.Blip3D.Samples {

    /// <summary>
    /// Makes an object from a prompt or from pictures when the scene starts, and places it at this transform.
    /// </summary>
    /// <remarks>
    /// Add it to an empty GameObject and enter Play mode. AI Model Hub downloads the models the first time. The object is
    /// also saved as a GLB file, and its path is in the Console.
    /// </remarks>
    public class GenerateObject : MonoBehaviour {

        [SerializeField, TextArea] private string _prompt = "A weathered brass telescope";

        [Tooltip("One to four views of the same object. They replace the prompt.")]
        [SerializeField] private Texture2D[] _pictures = Array.Empty<Texture2D>();

        [SerializeField] private int _seed = 42;

        private GltfImport _import;

        private async Awaitable Start() {
            try {
                string path = Path.Combine(Application.persistentDataPath, "BLIP-3D.glb");
                await GenerateAsync(path);
                await ShowAsync(path);
                Debug.Log($"Saved the object to {path}");
            } catch (OperationCanceledException) {
                // Play mode ended.
            }
        }

        private async Awaitable GenerateAsync(string path) {
            var pipeline = new Blip3DPipeline();
            var settings = new GenerationSettings { Seed = _seed };
            var progress = new Progress<GenerationProgress>(p => name = $"{p.Stage} {p.Fraction:P0}");
            using var mesh = _pictures.Length > 0
                ? await pipeline.GenerateAsync(Array.ConvertAll(_pictures, p => ConditionImage.FromTexture(p)), settings, progress, destroyCancellationToken)
                : await pipeline.GenerateAsync(_prompt, settings, progress, destroyCancellationToken);
            if (!await GlbExport.SaveAsync(path, mesh)) {
                throw new IOException($"Could not write {path}.");
            }
        }

        private async Awaitable ShowAsync(string path) {
            _import = new GltfImport();
            if (!await _import.LoadFile(path, cancellationToken: destroyCancellationToken)
                || !await _import.InstantiateMainSceneAsync(transform, destroyCancellationToken)) {
                throw new IOException($"Could not load {path}.");
            }
        }

        private void OnDestroy() => _import?.Dispose();
    }
}
