using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.TestTools;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The real image encoders on a picture (tools/make_dino_reference.py writes it and its DINO tokens to .cache/real),
    /// and the picture through the whole cascade. Ignored when a file is missing.
    /// </summary>
    public class RealImageTest {

        private const BackendType Backend = BackendType.GPUCompute;
        internal const string Picture = "typewriter";
        private const string DinoFile = "dinov3_vitl16_q8_0.gguf";
        private const string ReferenceScript = "tools/make_dino_reference.py <image> " + Picture;

        private static ConditionImage LoadPicture() {
            var texture = new Texture2D(2, 2);
            try {
                Assert.That(texture.LoadImage(File.ReadAllBytes(CacheFiles.Path("real", Picture + ".png", ReferenceScript))));
                return ConditionImage.FromTexture(texture);
            } finally {
                UnityEngine.Object.DestroyImmediate(texture);
            }
        }

        private static DinoEncoder OpenDino(string file) =>
            DinoEncoder.FromGguf(CacheFiles.Path("gguf", file, "tools/convert_dino.py --type <type>"), Backend);

        private static T OpenHub<T>(Func<T> open) {
            try {
                return open();
            } catch (Exception e) when (e is FileNotFoundException or InvalidOperationException) {
                Assert.Ignore($"A file of {QwenEncoder.DefaultModelId} is not downloaded: {e.Message}");
                return default;
            }
        }

        /// <summary>The record of the picture. Its tensors go to <paramref name="owned"/>.</summary>
        internal static ConditionRecord Encode(List<Tensor> owned) {
            var image = LoadPicture();
            using var encoder = OpenEncoder();
            var watch = Stopwatch.StartNew();
            var record = SyncTask.Run(encoder.EncodeImageAsync(image, sync: true));
            Debug.Log($"Encoded the picture to {record.QwenTokens} Qwen and {record.DinoTokens} DINO tokens in {watch.ElapsedMilliseconds} ms (with the uploads)");
            owned.Add(record.Qwen);
            owned.Add(record.Dino);
            return record;
        }

        private static ConditionEncoder OpenEncoder() => new ConditionEncoder(
            OpenHub(() => QwenEncoder.FromSingleFile(backend: Backend)),
            OpenHub(() => QwenVisionEncoder.FromSingleFile(backend: Backend)),
            OpenDino(DinoFile));

        /// <summary>The record of the picture for the towers on the 64³ grid. Its tensors go to
        /// <paramref name="owned"/>.</summary>
        internal static ConditionRecord EncodeFine(List<Tensor> owned) {
            var image = LoadPicture();
            using var encoder = OpenEncoder();
            var (record, fine) = SyncTask.Run(encoder.EncodeImageForCascadeAsync(image, sync: true));
            owned.AddRange(new Tensor[] { record.Qwen, record.Dino, fine.Dino });
            Assert.That(fine.DinoTokens, Is.GreaterThan(3 * record.DinoTokens));
            return fine;
        }

        /// <summary>The error of each token (a row of <paramref name="channels"/> values) relative to its norm.</summary>
        private static double[] TokenErrors(float[] expected, float[] actual, int channels) {
            Assert.That(actual.Length, Is.EqualTo(expected.Length));
            var errors = new double[expected.Length / channels];
            for (int t = 0; t < errors.Length; t++) {
                double diff = 0, norm = 0;
                for (int c = t * channels; c < (t + 1) * channels; c++) {
                    Assert.That(float.IsFinite(actual[c]));
                    diff += (double)(expected[c] - actual[c]) * (expected[c] - actual[c]);
                    norm += (double)expected[c] * expected[c];
                }
                errors[t] = Math.Sqrt(diff / norm);
            }
            return errors;
        }

        /// <summary>The tokens of the quantized DINOv3 against the float32 weights in transformers.</summary>
        [TestCase(DinoFile, 0.1)]
        [TestCase("dinov3_vitl16_q4_k.gguf", 0.5)]
        public void Dino_IsCloseToFloat32(string file, double bound) {
            byte[] bytes = File.ReadAllBytes(CacheFiles.Path("real", Picture + ".dino", ReferenceScript));
            var expected = new float[bytes.Length / 4];
            Buffer.BlockCopy(bytes, 0, expected, 0, bytes.Length);
            var image = LoadPicture();
            using var encoder = OpenDino(file);
            // The first run uploads the weights and compiles the shaders.
            SyncTask.Run(encoder.EncodeAsync(new[] { image }, sync: true)).tokens.Dispose();
            var watch = Stopwatch.StartNew();
            var (tokens, _) = SyncTask.Run(encoder.EncodeAsync(new[] { image }, sync: true));
            using (tokens) {
                float[] actual = tokens.DownloadToArray();
                long time = watch.ElapsedMilliseconds;
                var errors = TokenErrors(expected, actual, tokens.shape[2]);
                Debug.Log($"{file}: {tokens.shape} in {time} ms; relative error per token {errors.Average():F4} on average, {errors.Max():F4} at most");
                Assert.That(errors.Average(), Is.LessThan(bound));
            }
        }

        /// <summary>The hidden states of the image prompt with the language model in Q4_K_M against Q8_0.</summary>
        [Test]
        public void Qwen_Q4KM_IsCloseToQ8_0() {
            var image = LoadPicture();
            using var vision = OpenHub(() => QwenVisionEncoder.FromSingleFile(backend: Backend));
            SyncTask.Run(vision.EncodeAsync(new[] { image }, sync: true)).Dispose();
            var watch = Stopwatch.StartNew();
            using var features = SyncTask.Run(vision.EncodeAsync(new[] { image }, sync: true));
            features.Features.DownloadToArray();
            Debug.Log($"Vision tower: {features.Features.shape} in {watch.ElapsedMilliseconds} ms");
            vision.Unload();

            var values = new List<float[]>();
            int channels = 0;
            foreach (string file in new[] { "Qwen3VL-2B-Instruct-Q8_0.gguf", QwenEncoder.DefaultFile }) {
                using var encoder = OpenHub(() => QwenEncoder.FromSingleFile(QwenEncoder.DefaultModelId, file, Backend));
                using var dino = new Tensor<float>(new TensorShape(1, 1, 1024));
                SyncTask.Run(encoder.EncodeImagesAsync(features, dino, new[] { 0 }, sync: true)).Qwen.Dispose();
                watch.Restart();
                var record = SyncTask.Run(encoder.EncodeImagesAsync(features, dino, new[] { 0 }, sync: true));
                using var qwen = record.Qwen;
                channels = qwen.shape[2];
                values.Add(qwen.DownloadToArray());
                Debug.Log($"{file}: {qwen.shape}, {record.QwenKeep.Count(k => k)} kept, in {watch.ElapsedMilliseconds} ms");
            }
            var errors = TokenErrors(values[0], values[1], channels);
            Debug.Log($"Q4_K_M against Q8_0: relative error per token {errors.Average():F4} on average, {errors.Max():F4} at most");
            Assert.That(errors.Average(), Is.LessThan(0.3));
        }

        /// <summary>
        /// The voxels of the sparse structure stage from the smaller encoder files against those from the Q8_0 files,
        /// with the same noise.
        /// </summary>
        [Test, Timeout(1800000)]
        public void SmallerEncoders_GiveNearlyTheSameVoxels() {
            const string q8 = "Qwen3VL-2B-Instruct-Q8_0.gguf", q4k = "dinov3_vitl16_q4_k.gguf";
            var image = LoadPicture();
            using var tower = RealSparseStructureTest.Open("blip3d_ss_q4_k.gguf");
            using var noise = new Tensor<float>(new TensorShape(1, 8, 16, 16, 16), RealSparseStructureTest.Gaussian(8 * 16 * 16 * 16, 0));
            HashSet<Vector3Int> Voxels(string language, string dino) {
                ConditionRecord record;
                using (var encoder = new ConditionEncoder(
                    OpenHub(() => QwenEncoder.FromSingleFile(QwenEncoder.DefaultModelId, language, Backend)),
                    OpenHub(() => QwenVisionEncoder.FromSingleFile(backend: Backend)), OpenDino(dino))) {
                    record = SyncTask.Run(encoder.EncodeImageAsync(image, sync: true));
                }
                using (record.Qwen)
                using (record.Dino)
                using (var latent = SyncTask.Run(tower.SampleSparseStructureAsync(record, noise, StageParams.ImageSparseStructure, sync: true))) {
                    var grid = RealSparseStructureTest.Decode(latent, $"{Picture}_{Path.GetFileNameWithoutExtension(language)}_{Path.GetFileNameWithoutExtension(dino)}");
                    if (grid == null) {
                        Assert.Ignore("The sparse structure decoder is missing.");
                    }
                    return new HashSet<Vector3Int>(grid.Cells.Select(c => new Vector3Int(c.x, c.y, c.z)));
                }
            }
            var baseline = Voxels(q8, DinoFile);
            foreach (var (language, dino) in new[] { (q8, q4k), (QwenEncoder.DefaultFile, DinoFile), (QwenEncoder.DefaultFile, q4k) }) {
                var voxels = Voxels(language, dino);
                int shared = voxels.Count(baseline.Contains);
                double iou = (double)shared / (voxels.Count + baseline.Count - shared);
                Debug.Log($"{language}, {dino}: {voxels.Count} voxels against {baseline.Count}, intersection over union {iou:F3}");
                Assert.That(iou, Is.GreaterThan(0.5));
            }
        }

        /// <summary>
        /// The picture through the whole cascade with the image presets. Saves the decoded voxels for
        /// <see cref="RealMeshTest"/>, then writes the mesh and the GLB file to .cache/real.
        /// </summary>
        [UnityTest, Timeout(1800000)]
        public IEnumerator Picture_GivesATexturedMesh() {
            var (shape, texture) = RealShapeTest.Generate(Picture, () => Encode(new List<Tensor>()), StageParams.ImageSparseStructure, StageParams.ImageTexture);
            if (shape == null) {
                yield break;
            }
            VoxelCache.Save(RealMeshTest.Stem(Picture) + ".voxels", shape, texture);
            yield return RealMeshTest.Write(Picture, shape, texture);
        }

        /// <summary>
        /// The picture through <see cref="Blip3DPipeline"/> at one speed, with the models of AI Model Hub. Logs the time of
        /// each stage. Run each speed in its own process.
        /// </summary>
        [Explicit("Profiling: runs the whole pipeline.")]
        [UnityTest, Timeout(3600000)]
        public IEnumerator Pipeline_TimeOfEachStage([Values] GenerationSpeed speed) {
            var image = LoadPicture();
            var stages = new List<(GenerationStage Stage, double Start)>();
            var watch = Stopwatch.StartNew();
            var progress = new StageClock(stage => {
                if (stages.Count == 0 || stages[^1].Stage != stage) {
                    stages.Add((stage, watch.Elapsed.TotalSeconds));
                }
            });
            var settings = new GenerationSettings { Seed = 42, Speed = speed };
            var task = new Blip3DPipeline().GenerateAsync(new[] { image }, settings, progress);
            while (!task.IsCompleted) {
                yield return null;
            }
            double end = watch.Elapsed.TotalSeconds;
            using var mesh = task.Result;
            var times = stages.Select((s, i) => $"{s.Stage} {(i + 1 < stages.Count ? stages[i + 1].Start : end) - s.Start:F1} s");
            Debug.Log($"TIME {speed}: {string.Join(", ", times)}; total {end:F1} s; {mesh.Mesh.triangles.Length / 3} triangles");
        }

        /// <summary>Passes the stage of each report on at once.</summary>
        private sealed class StageClock : IProgress<GenerationProgress> {
            private readonly Action<GenerationStage> _stage;

            public StageClock(Action<GenerationStage> stage) => _stage = stage;

            public void Report(GenerationProgress value) => _stage(value.Stage);
        }
    }
}
