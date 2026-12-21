using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Doji.AI.ModelHub;
using Doji.Downloads;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Makes a textured mesh from a prompt or from pictures of an object: all stages of BLIP-3D in one call.
    /// </summary>
    /// <remarks>
    /// The stages run one after the other over many frames. Each opens its models, and frees them before the next one
    /// starts, so that only one stage takes VRAM. AI Model Hub downloads the models on the first run. Run one generation
    /// at a time.
    /// </remarks>
    public sealed class Blip3DPipeline {

        /// <summary>The Hugging Face repository with the models of BLIP-3D. Qwen3-VL comes from
        /// <see cref="QwenEncoder.DefaultModelId"/>.</summary>
        public const string ModelId = "julienkay/BLIP-3D-gguf";

        private const string DinoFile = "dinov3_vitl16_q8_0.gguf";
        private const string StructureTower = "blip3d_ss_q4_k.gguf", StructureDecoder = "trellis_ss_dec_f16.gguf";
        private const string ShapeTower = "blip3d_shape_q8_0.gguf", FineShapeTower = "blip3d_shape_1024_q8_0.gguf";
        private const string TextureTower = "blip3d_tex_q4_k.gguf", FineTextureTower = "blip3d_tex_1024_q4_k.gguf";
        private const string ShapeDecoderFile = "trellis2_shape_dec_q8_0.gguf", TextureDecoderFile = "trellis2_tex_dec_q8_0.gguf";

        private const int StructureChannels = 8, StructureResolution = 16;

        private readonly string _modelFolder;

        /// <param name="modelFolder">A folder with the GGUF files, or null. Files that are not there come from AI Model
        /// Hub.</param>
        public Blip3DPipeline(string modelFolder = null) {
            _modelFolder = modelFolder;
        }

        /// <summary>
        /// Called with the coarse form of the object after the structure stage, and with a finer one during the shape
        /// stage of <see cref="GenerationQuality.High"/>.
        /// </summary>
        public Action<VoxelGrid> StructureReady { get; set; }

        /// <summary>Called with the shape of the object, which has no texture yet.</summary>
        public Action<ShapeVoxels> ShapeReady { get; set; }

        /// <summary>Makes the object that <paramref name="prompt"/> describes.</summary>
        /// <returns>The mesh and its textures. The caller disposes it.</returns>
        /// <exception cref="OperationCanceledException"><paramref name="cancellationToken"/> stopped the generation. Its
        /// memory is free.</exception>
        public Task<TexturedMesh> GenerateAsync(string prompt, GenerationSettings settings = null,
            IProgress<GenerationProgress> progress = null, CancellationToken cancellationToken = default) {
            if (string.IsNullOrWhiteSpace(prompt)) {
                throw new ArgumentException("The prompt is empty.", nameof(prompt));
            }
            return new Run(this, prompt.Trim(), null, settings ?? new GenerationSettings(), progress, cancellationToken).ExecuteAsync();
        }

        /// <summary>
        /// Makes the object of one to <see cref="ConditionEncoder.MaxViews"/> pictures, which show it from any directions.
        /// </summary>
        /// <inheritdoc cref="GenerateAsync(string, GenerationSettings, IProgress{GenerationProgress}, CancellationToken)"/>
        public Task<TexturedMesh> GenerateAsync(IReadOnlyList<ConditionImage> images, GenerationSettings settings = null,
            IProgress<GenerationProgress> progress = null, CancellationToken cancellationToken = default) {
            if (images == null || images.Count < 1 || images.Count > ConditionEncoder.MaxViews) {
                throw new ArgumentException($"BLIP-3D takes 1 to {ConditionEncoder.MaxViews} images, not {images?.Count ?? 0}.", nameof(images));
            }
            return new Run(this, null, images, settings ?? new GenerationSettings(), progress, cancellationToken).ExecuteAsync();
        }

        private bool InFolder(string file, out string path) {
            path = string.IsNullOrEmpty(_modelFolder) ? null : Path.Combine(_modelFolder, file);
            return path != null && File.Exists(path);
        }

        /// <summary>One generation.</summary>
        private sealed class Run {

            private readonly Blip3DPipeline _pipeline;
            private readonly string _prompt;
            private readonly IReadOnlyList<ConditionImage> _images;
            private readonly GenerationSettings _settings;
            private readonly CancellationToken _cancellation;
            private readonly ProgressPlan _progress;
            private readonly System.Random _random;
            private readonly List<Tensor> _tensors = new();
            private readonly Dictionary<string, string> _paths = new();

            public Run(Blip3DPipeline pipeline, string prompt, IReadOnlyList<ConditionImage> images, GenerationSettings settings,
                IProgress<GenerationProgress> progress, CancellationToken cancellation) {
                _pipeline = pipeline;
                _prompt = prompt;
                _images = images;
                _settings = settings;
                _cancellation = cancellation;
                _progress = new ProgressPlan(High, progress);
                _random = new System.Random(settings.Seed);
            }

            private bool High => _settings.Quality == GenerationQuality.High;

            private bool Fast => _settings.Speed == GenerationSpeed.Fast;

            public async Task<TexturedMesh> ExecuteAsync() {
                ModelRunner.Cancellation.Value = _cancellation;
                try {
                    _progress.Begin(GenerationWork.Models);
                    await FindModelsAsync();

                    _progress.Begin(GenerationWork.Encode);
                    var (record, fineRecord) = await EncodeAsync();

                    var voxels = await SampleStructureAsync(record);
                    _pipeline.StructureReady?.Invoke(voxels);

                    _progress.Begin(GenerationWork.ShapeFlow);
                    var shapeLatent = await SampleShapeAsync(ShapeTower, record, voxels);
                    if (High) {
                        _progress.Begin(GenerationWork.Upsample);
                        using (var decoder = ShapeDecoder.FromGguf(_paths[ShapeDecoderFile])) {
                            voxels = await decoder.UpsampleAsync(shapeLatent, voxels);
                        }
                        _cancellation.ThrowIfCancellationRequested();
                        _pipeline.StructureReady?.Invoke(voxels);
                        _progress.Begin(GenerationWork.FineShapeFlow);
                        shapeLatent = await SampleShapeAsync(FineShapeTower, fineRecord, voxels);
                    }

                    _progress.Begin(GenerationWork.ShapeDecoder);
                    ShapeVoxels shape;
                    using (var decoder = ShapeDecoder.FromGguf(_paths[ShapeDecoderFile])) {
                        shape = await decoder.DecodeAsync(shapeLatent, voxels);
                    }
                    _cancellation.ThrowIfCancellationRequested();
                    _pipeline.ShapeReady?.Invoke(shape);

                    // The mesh steps that need only the shape run on the CPU while the texture flow runs on the GPU.
                    return await TexturedMesh.CreateAsync(shape, async () => {
                        var texture = await SampleTextureAsync(fineRecord, voxels, shapeLatent, shape);
                        DisposeTensors();
                        _progress.Begin(GenerationWork.Mesh);
                        return texture;
                    }, _settings.MaxTriangles, _settings.TextureSize, new Reporter(_progress.Report), _cancellation);
                } finally {
                    DisposeTensors();
                }
            }

            private void DisposeTensors() {
                foreach (var tensor in _tensors) {
                    tensor.Dispose();
                }
                _tensors.Clear();
            }

            private T Own<T>(T tensor) where T : Tensor {
                _tensors.Add(tensor);
                return tensor;
            }

            /// <summary>Finds or downloads the files of all stages, so that a missing file does not stop a generation in the
            /// middle.</summary>
            private async Task FindModelsAsync() {
                var files = new List<(string Model, string File)> {
                    (QwenEncoder.DefaultModelId, QwenEncoder.DefaultFile),
                    (ModelId, StructureTower), (ModelId, StructureDecoder), (ModelId, ShapeTower), (ModelId, ShapeDecoderFile),
                    (ModelId, High ? FineTextureTower : TextureTower), (ModelId, TextureDecoderFile),
                };
                if (High) {
                    files.Add((ModelId, FineShapeTower));
                }
                if (_images != null) {
                    files.Add((QwenEncoder.DefaultModelId, QwenVisionEncoder.DefaultFile));
                    files.Add((ModelId, DinoFile));
                }
                var fromHub = new List<(string Model, string File)>();
                foreach (var file in files) {
                    if (_pipeline.InFolder(file.File, out string path)) {
                        _paths[file.File] = path;
                    } else {
                        fromHub.Add(file);
                    }
                }
                if (fromHub.Count == 0) {
                    return;
                }
                var requests = fromHub.GroupBy(f => f.Model).Select(g => HubRequest.Files(g.Key, g.Select(f => f.File).ToArray())).ToArray();
                await Hub.EnsureAvailableAsync(requests, new DownloadReporter(_progress), _cancellation);
                foreach (var (model, file) in fromHub) {
                    _paths[file] = await Hub.GetFilePathAsync(model, file, null, _cancellation);
                }
            }

            /// <summary>The conditioning of the first stages, and that of the stages at the final resolution.</summary>
            private async Task<(ConditionRecord record, ConditionRecord fine)> EncodeAsync() {
                ConditionRecord record, fine;
                using var encoder = new ConditionEncoder(QwenEncoder.FromGguf(_paths[QwenEncoder.DefaultFile]),
                    _images != null ? QwenVisionEncoder.FromGguf(_paths[QwenVisionEncoder.DefaultFile]) : null,
                    _images != null ? DinoEncoder.FromGguf(_paths[DinoFile]) : null);
                if (_images == null) {
                    record = fine = await encoder.EncodeTextAsync(_prompt);
                } else if (High && _images.Count == 1) {
                    (record, fine) = await encoder.EncodeImageForCascadeAsync(_images[0]);
                    Own(fine.Dino);
                } else {
                    record = fine = await encoder.EncodeImagesAsync(_images);
                }
                Own(record.Qwen);
                if (record.Dino != null) {
                    Own(record.Dino);
                }
                return (record, fine);
            }

            private async Task<VoxelGrid> SampleStructureAsync(ConditionRecord record) {
                _progress.Begin(GenerationWork.StructureFlow);
                var parameters = Fast
                    ? _images == null ? StageParams.FastTextSparseStructure : StageParams.FastImageSparseStructure
                    : _images == null ? StageParams.TextSparseStructure : StageParams.ImageSparseStructure;
                Tensor<float> latent;
                using (var tower = Tower.FromGguf(_paths[StructureTower])) {
                    var noise = Noise(new TensorShape(1, StructureChannels, StructureResolution, StructureResolution, StructureResolution));
                    latent = Own(await tower.SampleSparseStructureAsync(record, noise, parameters, Steps(parameters)));
                }
                using var decoder = SparseStructureDecoder.FromGguf(_paths[StructureDecoder]);
                var voxels = await decoder.DecodeAsync(latent);
                if (voxels.Count == 0) {
                    throw new InvalidOperationException("The models found no object for this input. Try another seed.");
                }
                return voxels;
            }

            private async Task<Tensor<float>> SampleShapeAsync(string file, ConditionRecord record, VoxelGrid voxels) {
                using var tower = Tower.FromGguf(_paths[file]);
                var noise = Noise(new TensorShape(1, voxels.Count, tower.Config.OutChannels));
                var parameters = Fast ? StageParams.FastShape : StageParams.Shape;
                return Own(await tower.SampleShapeAsync(record, voxels, noise, parameters, Steps(parameters)));
            }

            private async Task<TextureVoxels> SampleTextureAsync(ConditionRecord record, VoxelGrid voxels, Tensor<float> shapeLatent,
                ShapeVoxels shape) {
                _progress.Begin(GenerationWork.TextureFlow);
                var parameters = Fast
                    ? _images == null ? StageParams.FastTextTexture : StageParams.FastImageTexture
                    : _images == null ? StageParams.TextTexture : StageParams.ImageTexture;
                Tensor<float> latent;
                using (var tower = Tower.FromGguf(_paths[High ? FineTextureTower : TextureTower])) {
                    var noise = Noise(new TensorShape(1, voxels.Count, tower.Config.OutChannels));
                    latent = Own(await tower.SampleTextureAsync(record, voxels, shapeLatent, noise, parameters, Steps(parameters)));
                }
                _progress.Begin(GenerationWork.TextureDecoder);
                using var decoder = TextureDecoder.FromGguf(_paths[TextureDecoderFile]);
                return await decoder.DecodeAsync(latent, voxels, shape);
            }

            private Tensor<float> Noise(TensorShape shape) {
                var values = new float[shape.length];
                for (int i = 0; i < values.Length; i++) {
                    double u = 1.0 - _random.NextDouble(), v = _random.NextDouble();
                    values[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u)) * Math.Cos(2.0 * Math.PI * v));
                }
                return Own(new Tensor<float>(shape, values));
            }

            /// <summary>Reports the steps of a flow. A step with guidance counts twice, because it is two passes.</summary>
            private Action<int, Tensor<float>> Steps(StageParams parameters) {
                double[] times = parameters.Times();
                var ends = new float[parameters.Steps];
                float total = 0;
                for (int i = 0; i < ends.Length; i++) {
                    total += parameters.Guided(times[i]) ? 2 : 1;
                    ends[i] = total;
                }
                return (i, _) => _progress.Report(ends[i] / total);
            }
        }

        /// <summary>Passes each value on at once. <see cref="Progress{T}"/> posts it to a later frame.</summary>
        private sealed class Reporter : IProgress<float> {
            private readonly Action<float> _report;

            public Reporter(Action<float> report) => _report = report;

            public void Report(float value) => _report(value);
        }

        private sealed class DownloadReporter : IProgress<DownloadProgress> {
            private readonly ProgressPlan _progress;

            public DownloadReporter(ProgressPlan progress) => _progress = progress;

            public void Report(DownloadProgress value) {
                if (value.TotalBytes > 0) {
                    _progress.Report((float)((double)value.DownloadedBytes / value.TotalBytes.Value));
                }
            }
        }
    }
}
