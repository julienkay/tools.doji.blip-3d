using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine.TestTools;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The 1024³ cascade on the picture of <see cref="RealImageTest"/>, from the cached shape latent of
    /// <see cref="RealFlowTest"/>: the fine voxels, the shape and texture stages on them, the decoders and the GLB file.
    /// Each stage keeps its result in .cache/real, so a later stage can run again without the ones before it.
    /// </summary>
    public class RealCascadeTest {

        private const BackendType Backend = BackendType.GPUCompute;
        internal const string Name = RealImageTest.Picture + " 1024";
        private const string ShapeTower = "blip3d_shape_1024_q8_0.gguf", TextureTower = "blip3d_tex_1024_q4_k.gguf";

        private static string StagePath(string stage) => Path.Combine(CacheFiles.Root, "real", $"{RealImageTest.Picture}_1024.{stage}");

        private static string Gguf(string file, string howToMake) => CacheFiles.Path("gguf", file, howToMake);

        private static float[] Cached(string stage, Func<float[]> make) {
            string path = StagePath(stage);
            if (File.Exists(path)) {
                byte[] bytes = File.ReadAllBytes(path);
                var values = new float[bytes.Length / 4];
                Buffer.BlockCopy(bytes, 0, values, 0, bytes.Length);
                return values;
            }
            var made = make();
            var buffer = new byte[4 * made.Length];
            Buffer.BlockCopy(made, 0, buffer, 0, buffer.Length);
            File.WriteAllBytes(path, buffer);
            return made;
        }

        /// <summary>The voxels of the 64³ grid.</summary>
        private static VoxelGrid FineVoxels() {
            const int resolution = 64;
            float[] occupied = Cached("voxels", () => {
                var inputs = RealFlowTest.GetInputs();
                var coarse = RealFlowTest.Grid(inputs);
                using var latent = new Tensor<float>(new TensorShape(1, coarse.Count, 32), inputs.Latent);
                using var decoder = ShapeDecoder.FromGguf(Gguf("trellis2_shape_dec_q8_0.gguf", "tools/convert_shape_decoder.py"), Backend);
                var watch = Stopwatch.StartNew();
                var fine = SyncTask.Run(decoder.UpsampleAsync(latent, coarse, sync: true));
                Debug.Log($"CASCADE {coarse.Count} voxels at 32³ give {fine.Count} at 64³ in {watch.ElapsedMilliseconds} ms (with the upload)");
                var values = new float[resolution * resolution * resolution];
                foreach (var c in fine.Cells) {
                    values[(c.x * resolution + c.y) * resolution + c.z] = 1;
                }
                return values;
            });
            return new VoxelGrid(resolution, occupied.Select(v => v > 0).ToArray());
        }

        [Test, Timeout(600000)]
        public void Upsample_GivesTheFineVoxels() {
            var fine = FineVoxels();
            Assert.That(fine.Count, Is.InRange(4000, 100000));
        }

        /// <summary>The latent of a stage, from its noise of <paramref name="seed"/>.</summary>
        private static float[] Sample(string stage, string towerFile, int seed, VoxelGrid voxels,
            Func<Tower, ConditionRecord, Tensor<float>, Action<int, Tensor<float>>, Tensor<float>> sample) => Cached(stage, () => {
                var owned = new List<Tensor>();
                try {
                    using var tower = Tower.FromGguf(Gguf(towerFile, "tools/fetch_tower.py and tools/convert_tower.py <tower>_1024"), Backend);
                    var record = RealImageTest.EncodeFine(owned);
                    int channels = tower.Config.OutChannels;
                    var noise = new Tensor<float>(new TensorShape(1, voxels.Count, channels), RealSparseStructureTest.Gaussian(voxels.Count * channels, seed));
                    owned.Add(noise);
                    var watch = Stopwatch.StartNew();
                    var latent = sample(tower, record, noise, (i, x) => Debug.Log($"CASCADE {stage} step {i} at {watch.ElapsedMilliseconds / 1000} s"));
                    owned.Add(latent);
                    float[] values = latent.DownloadToArray();
                    double mean = values.Average(), std = Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
                    Debug.Log($"CASCADE {towerFile}: {voxels.Count} voxels, {record.DinoTokens + record.QwenTokens} tokens, {watch.ElapsedMilliseconds} ms; latent mean {mean:F3}, std {std:F3}");
                    Assert.That(values.All(float.IsFinite));
                    return values;
                } finally {
                    owned.ForEach(o => o.Dispose());
                }
            });

        /// <summary>
        /// The whole second half of the cascade. Writes the decoded voxels for <see cref="RealMeshTest"/> and the GLB file to
        /// .cache/real.
        /// </summary>
        [Explicit("Samples two flows on tens of thousands of voxels: more than half an hour.")]
        [UnityTest, Timeout(10800000)]
        public IEnumerator Picture_GivesA1024Mesh() {
            var voxels = FineVoxels();
            float[] shapeValues = Sample("shape", ShapeTower, 1, voxels, (tower, record, noise, callback) =>
                SyncTask.Run(tower.SampleShapeAsync(record, voxels, noise, StageParams.Shape, callback, sync: true)));
            using var shapeLatent = new Tensor<float>(new TensorShape(1, voxels.Count, shapeValues.Length / voxels.Count), shapeValues);
            float[] textureValues = Sample("texture", TextureTower, 2, voxels, (tower, record, noise, callback) =>
                SyncTask.Run(tower.SampleTextureAsync(record, voxels, shapeLatent, noise, StageParams.ImageTexture, callback, sync: true)));
            using var textureLatent = new Tensor<float>(new TensorShape(1, voxels.Count, textureValues.Length / voxels.Count), textureValues);

            var watch = Stopwatch.StartNew();
            ShapeVoxels shape;
            using (var decoder = ShapeDecoder.FromGguf(Gguf("trellis2_shape_dec_q8_0.gguf", "tools/convert_shape_decoder.py"), Backend)) {
                shape = SyncTask.Run(decoder.DecodeAsync(shapeLatent, voxels, sync: true));
            }
            Debug.Log($"CASCADE shape decoder: {voxels.Count} -> {string.Join(" -> ", shape.Subdivisions.Counts)} voxels at {shape.Resolution}³ in {watch.ElapsedMilliseconds} ms (with the upload)");
            Assert.That(shape.Features.All(float.IsFinite));
            watch.Restart();
            TextureVoxels texture;
            using (var decoder = TextureDecoder.FromGguf(Gguf("trellis2_tex_dec_q8_0.gguf", "tools/convert_shape_decoder.py --decoder tex"), Backend)) {
                texture = SyncTask.Run(decoder.DecodeAsync(textureLatent, voxels, shape, sync: true));
            }
            Debug.Log($"CASCADE texture decoder: {watch.ElapsedMilliseconds} ms (with the upload)");
            Assert.That(texture.Features.All(float.IsFinite));
            VoxelCache.Save(RealMeshTest.Stem(Name) + ".voxels", shape, texture);
            yield return RealMeshTest.Write(Name, shape, texture, fullDetail: false);
        }

        /// <summary>
        /// The time and the velocity of one pass of the shape flow with float32 and with integer attention, on the sampled
        /// latent mixed with noise and the conditioning of the picture.
        /// </summary>
        [Explicit("Profiling.")]
        [Test, Timeout(3600000)]
        public void Attention_OfEachKernel() {
            var voxels = FineVoxels();
            float[] latent = Cached("shape", () => throw new IgnoreException("Run Picture_GivesA1024Mesh first."));
            int channels = latent.Length / voxels.Count;
            var tower = Tower.FromGguf(Gguf(ShapeTower, "tools/convert_tower.py"), Backend);
            float[] condValues = Cached("cond", () => {
                var owned = new List<Tensor>();
                try {
                    var (pair, conditional) = SyncTask.Run(tower.Conditioning.ExecuteAsync(RealImageTest.EncodeFine(owned), sync: true));
                    owned.Add(pair);
                    owned.Add(conditional);
                    return conditional.DownloadToArray();
                } finally {
                    owned.ForEach(o => o.Dispose());
                }
            });
            int width = tower.Config.CondChannels;
            using var cond = new Tensor<float>(new TensorShape(1, condValues.Length / width, width), condValues);
            float[] noise = RealSparseStructureTest.Gaussian(latent.Length, 5);
            float[] positions = voxels.Cells.SelectMany(c => new float[] { c.x, c.y, c.z }).ToArray();
            tower.Dispose();
            var references = new Dictionary<(int, float), float[]>();
            try {
                foreach (var (name, attention, count) in new[] {
                    // The float32 kernel is one submission per layer: on all voxels it could run into the reset of Windows.
                    ("float32", false, voxels.Count / 2), ("int8", true, voxels.Count / 2), ("int8", true, voxels.Count),
                }) {
                    Tower.IntegerAttention = attention;
                    using var variant = Tower.FromGguf(Gguf(ShapeTower, "tools/convert_tower.py"), Backend);
                    using var coords = new Tensor<float>(new TensorShape(count, 3), positions.Take(3 * count).ToArray());
                    bool warm = false;
                    foreach (float time in new[] { 0.95f, 0.7f, 0.3f }) {
                        using var x = new Tensor<float>(new TensorShape(1, count, channels), latent.Zip(noise, (l, e) => (1 - time) * l + time * e).Take(count * channels).ToArray());
                        using var t = new Tensor<float>(new TensorShape(1), new[] { 1000 * time });
                        if (!warm && attention) {
                            warm = true;
                            SyncTask.Run(variant.StructuredLatentFlow.ExecuteAsync(x, coords, t, cond, sync: true)).DownloadToArray();
                        }
                        var watch = Stopwatch.StartNew();
                        float[] v = SyncTask.Run(variant.StructuredLatentFlow.ExecuteAsync(x, coords, t, cond, sync: true)).DownloadToArray();
                        long milliseconds = watch.ElapsedMilliseconds;
                        references.TryAdd((count, time), v);
                        Debug.Log($"KERNEL {count} voxels, t = {time}, {name}: {milliseconds} ms, relative RMS error {RealFlowTest.RelativeError(references[(count, time)], v):F5}");
                    }
                }
            } finally {
                Tower.IntegerAttention = true;
            }
        }

        /// <summary>
        /// The GPU time of one pass of a flow by layer type, at growing parts of the fine voxels, with random inputs and the
        /// conditioning tokens of a picture at 1024 pixels.
        /// </summary>
        [Explicit("Profiling.")]
        [Test, Timeout(1800000)]
        public void Flow_Profile([Values(ShapeTower)] string file, [Values(0.25f, 0.5f, 1f)] float part) {
            const int tokens = 5200;
            var voxels = FineVoxels();
            int count = (int)(voxels.Count * part);
            using var tower = Tower.FromGguf(Gguf(file, "tools/convert_tower.py"), Backend);
            using var x = new Tensor<float>(new TensorShape(1, count, 32), RealSparseStructureTest.Gaussian(count * 32, 0));
            using var t = new Tensor<float>(new TensorShape(1), new[] { 700f });
            using var coords = new Tensor<float>(new TensorShape(count, 3), voxels.Cells.Take(count).SelectMany(c => new float[] { c.x, c.y, c.z }).ToArray());
            using var cond = new Tensor<float>(new TensorShape(1, tokens, tower.Config.CondChannels), RealSparseStructureTest.Gaussian(tokens * tower.Config.CondChannels, 1));
            // The first pass uploads the weights and compiles the kernels.
            tower.StructuredLatentFlow.Profile(x, coords, t, cond);
            var layers = tower.StructuredLatentFlow.Profile(x, coords, t, cond);
            Debug.Log($"PROFILE {file}, {count} voxels, {tokens} tokens: total {layers.Sum(l => l.Milliseconds):F0} ms\n" +
                string.Join("\n", layers.Take(12).Select(l => $"  {l.Layer}: {l.Milliseconds:F1} ms in {l.Count} layers")));
            for (int i = 0; i < 2; i++) {
                var watch = Stopwatch.StartNew();
                float[] v = SyncTask.Run(tower.StructuredLatentFlow.ExecuteAsync(x, coords, t, cond, sync: true)).DownloadToArray();
                Debug.Log($"PROFILE one pass: {watch.ElapsedMilliseconds} ms");
                Assert.That(v.All(float.IsFinite));
            }
        }
    }
}
