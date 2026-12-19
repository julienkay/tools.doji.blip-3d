using System;
using System.Collections.Generic;
using System.Threading;
using System.Threading.Tasks;
using Doji.AI.ModelHub;
using Doji.Downloads;
using Doji.Gguf;
using Unity.Collections;
using Unity.InferenceEngine;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// DINOv3 ViT-L/16, the image encoder that gives the flows the detail of the object: 1029 tokens for a view of
    /// 512 x 512 pixels. It sees the object alone, cropped and on black.
    /// </summary>
    public sealed class DinoEncoder : ModelRunner {

        private static readonly float3 Mean = new(0.485f, 0.456f, 0.406f), Std = new(0.229f, 0.224f, 0.225f);

        private readonly VisionConfig _config;

        private DinoEncoder(GgufFile file, VisionConfig config, BackendType backend)
            : base(VisionGguf.BuildDino(file, config), backend, layersPerFrame: 50) {
            _config = config;
        }

        /// <summary>Reshapes move their buffer instead of copying it, and the 64-channel heads use their own attention kernel.</summary>
        protected override ModelOptimizations Optimizations => new ModelOptimizations { ZeroCopyReshape = true, FlashAttention64 = true };

        /// <summary>Opens the encoder in the GGUF file at <paramref name="path"/> (tools/convert_dino.py).</summary>
        public static DinoEncoder FromGguf(string path, BackendType backend = BackendType.GPUCompute) {
            var file = GgufFile.Open(path);
            return new DinoEncoder(file, VisionGguf.DinoConfig(file), backend);
        }

        /// <summary>
        /// Opens the encoder from a GGUF file of a Hugging Face repository that AI Model Hub has already downloaded.
        /// </summary>
        public static DinoEncoder FromSingleFile(string modelId, string ggufFile, BackendType backend = BackendType.GPUCompute) {
            return FromGguf(Hub.GetFilePath(modelId, ggufFile), backend);
        }

        /// <summary>
        /// Opens the encoder from a GGUF file of a Hugging Face repository through AI Model Hub, which downloads it the
        /// first time.
        /// </summary>
        public static async Task<DinoEncoder> FromSingleFileAsync(string modelId, string ggufFile,
            BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null,
            CancellationToken cancellationToken = default) {
            string path = await Hub.GetFilePathAsync(modelId, ggufFile, progress, cancellationToken);
            return FromGguf(path, backend);
        }

        /// <summary>
        /// The tokens of <paramref name="images"/>, view after view, (1, tokens, 1024), and the view of each token. The
        /// caller owns the tensor.
        /// </summary>
        /// <param name="size">The side of the square that each view is resized to: 512, or 1024 for the towers of the
        /// 1024³ cascade.</param>
        public async Task<(Tensor<float> tokens, int[] views)> EncodeAsync(IReadOnlyList<ConditionImage> images, int size = 512, bool sync = false) {
            if (images == null || images.Count == 0) {
                throw new ArgumentException("DINOv3 needs at least one image.", nameof(images));
            }
            if (size < _config.Patch || size % _config.Patch != 0) {
                throw new ArgumentException($"The size must be a multiple of {_config.Patch}, not {size}.", nameof(size));
            }
            int side = size / _config.Patch, count = side * side, values = count * _config.PatchValues;
            var pixels = new NativeArray<float>(images.Count * values, Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
            Tensor<float> patches;
            try {
                for (int i = 0; i < images.Count; i++) {
                    images[i].DinoView(size).Patches(_config.Patch, 1, Mean, Std, pixels.Slice(i * values, values));
                }
                patches = new Tensor<float>(new TensorShape(images.Count, count, _config.PatchValues), pixels);
            } finally {
                pixels.Dispose();
            }
            // The patch centers, from -1 to 1 over the image.
            float Center(int i) => 2f * ((i + 0.5f) / side) - 1f;
            var (cos, sin) = VisionGguf.AxialRope(_config.PrefixTokens, count, n => (Center(n / side), Center(n % side)),
                _config.HeadDim, _config.RopeTheta, 2f * MathF.PI);
            using (patches)
            using (cos)
            using (sin) {
                SetInput("patches", patches);
                SetInput("cos", cos);
                SetInput("sin", sin);
                await RunAsync(sync);
                var tokens = (Tensor<float>)Worker.TakeOutput(0);
                var views = new int[images.Count * (_config.PrefixTokens + count)];
                for (int i = 0; i < views.Length; i++) {
                    views[i] = i / (_config.PrefixTokens + count);
                }
                return (tokens, views);
            }
        }
    }
}
