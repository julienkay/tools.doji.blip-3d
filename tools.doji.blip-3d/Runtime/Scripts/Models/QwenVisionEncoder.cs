using System;
using System.Collections.Generic;
using System.Linq;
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
    /// The vision tower of Qwen3-VL-2B-Instruct. It turns each image into the image tokens that
    /// <see cref="QwenEncoder"/> reads in place of the image in its prompt.
    /// </summary>
    public sealed class QwenVisionEncoder : ModelRunner {

        /// <summary>The vision tower in the GGUF repository of <see cref="QwenEncoder.DefaultModelId"/>.</summary>
        public const string DefaultFile = "mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf";

        /// <summary>The smallest image of the processor of Qwen3-VL, in pixels. Smaller ones are enlarged.</summary>
        private const int MinPixels = 65536;

        /// <summary>
        /// The most pixels of a single image: 1024 tokens. blip3d has no limit and gives a 4K photo 8100 tokens, but it
        /// was trained on renders of at most this size, and every token costs time in all three flows.
        /// </summary>
        private const int MaxPixels = 1024 * 1024;

        /// <summary>The image tokens of each view when there are several, as blip3d's <c>tok_per_view</c>.</summary>
        private const int TokensPerView = 256;

        private readonly VisionConfig _config;
        private Ops _ops;

        private QwenVisionEncoder(GgufFile file, VisionConfig config, BackendType backend)
            : base(VisionGguf.BuildQwen(file, config), backend, layersPerFrame: 50) {
            _config = config;
        }

        /// <summary>Reshapes move their buffer instead of copying it, and the 64-channel heads use their own attention kernel.</summary>
        protected override ModelOptimizations Optimizations => new ModelOptimizations { ZeroCopyReshape = true, FlashAttention64 = true };

        /// <summary>Opens the tower in the <c>mmproj</c> GGUF file at <paramref name="path"/>.</summary>
        public static QwenVisionEncoder FromGguf(string path, BackendType backend = BackendType.GPUCompute) {
            var file = GgufFile.Open(path);
            return new QwenVisionEncoder(file, VisionGguf.QwenConfig(file), backend);
        }

        /// <summary>
        /// Opens the tower from a GGUF file of a Hugging Face repository that AI Model Hub has already downloaded.
        /// </summary>
        public static QwenVisionEncoder FromSingleFile(string modelId = QwenEncoder.DefaultModelId, string ggufFile = DefaultFile,
            BackendType backend = BackendType.GPUCompute) {
            return FromGguf(Hub.GetFilePath(modelId, ggufFile), backend);
        }

        /// <summary>
        /// Opens the tower from a GGUF file of a Hugging Face repository through AI Model Hub, which downloads it the
        /// first time.
        /// </summary>
        public static async Task<QwenVisionEncoder> FromSingleFileAsync(string modelId = QwenEncoder.DefaultModelId, string ggufFile = DefaultFile,
            BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null,
            CancellationToken cancellationToken = default) {
            string path = await Hub.GetFilePathAsync(modelId, ggufFile, progress, cancellationToken);
            return FromGguf(path, backend);
        }

        /// <summary>
        /// The features of <paramref name="images"/>. The caller disposes them.
        /// </summary>
        public Task<QwenImageFeatures> EncodeAsync(IReadOnlyList<ConditionImage> images, bool sync = false) {
            if (images == null || images.Count == 0) {
                throw new ArgumentException("The vision tower needs at least one image.", nameof(images));
            }
            int factor = _config.Patch * _config.Merge;
            int maxPixels = images.Count == 1 ? MaxPixels : TokensPerView * factor * factor;
            return EncodeAsync(images.Select(i => i.QwenView(factor, MinPixels, maxPixels)).ToArray(), sync);
        }

        /// <summary>The features of images whose sides are multiples of the patch size times the merge size.</summary>
        internal async Task<QwenImageFeatures> EncodeAsync(RgbImage[] views, bool sync) {
            int factor = _config.Patch * _config.Merge;
            var grids = views.Select(v => new int2(v.Height / factor, v.Width / factor)).ToArray();
            int total = grids.Sum(g => g.x * g.y);
            // Row 0 stays zero, for the text tokens.
            var features = new Tensor<float>(new TensorShape(1 + _config.DeepStackLayers.Length, 1 + total, _config.OutChannels));
            try {
                _ops ??= new Ops(Backend);
                int at = 1;
                for (int i = 0; i < views.Length; i++) {
                    await RunAsync(views[i], sync);
                    _ops.WriteSlice(Worker.PeekOutput(0), features, new[] { at }, new[] { 1 });
                    _ops.ExecuteCommandBufferAndClear();
                    at += grids[i].x * grids[i].y;
                }
                return new QwenImageFeatures(features, grids);
            } catch {
                features.Dispose();
                throw;
            }
        }

        private async Task RunAsync(RgbImage view, bool sync) {
            int rows = view.Height / _config.Patch, columns = view.Width / _config.Patch, count = rows * columns;
            Tensor<float> patches;
            var pixels = new NativeArray<float>(count * _config.PatchValues, Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
            try {
                view.Patches(_config.Patch, _config.Merge, 0.5f, 0.5f, pixels.Slice());
                patches = new Tensor<float>(new TensorShape(1, count, _config.PatchValues), pixels);
            } finally {
                pixels.Dispose();
            }
            var (cos, sin) = VisionGguf.AxialRope(0, count, n => {
                int2 p = RgbImage.PatchAt(n, columns, _config.Merge);
                return (p.x, p.y);
            }, _config.HeadDim, _config.RopeTheta, 1f);
            var (indices, weights) = Positions(rows, columns);
            using (patches)
            using (cos)
            using (sin)
            using (indices)
            using (weights) {
                SetInput("patches", patches);
                SetInput("cos", cos);
                SetInput("sin", sin);
                SetInput("position_indices", indices);
                SetInput("position_weights", weights);
                await RunAsync(sync);
            }
        }

        /// <summary>
        /// The bilinear sample of the learned position table at each patch, with the corners of the image on the corners
        /// of the table (align_corners=True): the four entries and their weights.
        /// </summary>
        private (Tensor<int>, Tensor<float>) Positions(int rows, int columns) {
            int count = rows * columns, side = _config.PositionGrid;
            var indices = new int[4 * count];
            var weights = new float[4 * count];
            for (int n = 0; n < count; n++) {
                int2 p = RgbImage.PatchAt(n, columns, _config.Merge);
                var at = new float2(
                    rows > 1 ? p.x * ((side - 1f) / (rows - 1)) : 0f,
                    columns > 1 ? p.y * ((side - 1f) / (columns - 1)) : 0f);
                int2 low = math.min((int2)math.floor(at), side - 1), high = math.min(low + 1, side - 1);
                float2 t = at - low;
                void Set(int corner, int y, int x, float weight) {
                    indices[corner * count + n] = y * side + x;
                    weights[corner * count + n] = weight;
                }
                Set(0, low.x, low.y, (1 - t.x) * (1 - t.y));
                Set(1, low.x, high.y, (1 - t.x) * t.y);
                Set(2, high.x, low.y, t.x * (1 - t.y));
                Set(3, high.x, high.y, t.x * t.y);
            }
            return (new Tensor<int>(new TensorShape(4 * count), indices), new Tensor<float>(new TensorShape(4, count, 1), weights));
        }

        public override void Dispose() {
            _ops?.Dispose();
            _ops = null;
            base.Dispose();
        }
    }

    /// <summary>The image tokens of one prompt and the DeepStack features that go with them.</summary>
    public sealed class QwenImageFeatures : IDisposable {

        /// <summary>
        /// (1 + DeepStack layers, 1 + image tokens, hidden size): the tokens of all images, then the features for the
        /// output of each of the first layers. Row 0 is zero, for the text tokens.
        /// </summary>
        internal Tensor<float> Features { get; }

        /// <summary>The (rows, columns) of the tokens of each image.</summary>
        internal int2[] Grids { get; }

        internal QwenImageFeatures(Tensor<float> features, int2[] grids) {
            Features = features;
            Grids = grids;
        }

        public void Dispose() => Features.Dispose();
    }
}
