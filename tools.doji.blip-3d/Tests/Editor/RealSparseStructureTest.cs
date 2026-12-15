using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The converted sparse structure tower (tools/convert_tower.py) on seeded random conditioning: the velocity of
    /// each quantization type against the Q8_0 file, and the time of a full sample. Ignored when a file is missing.
    /// </summary>
    public class RealSparseStructureTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private const int Resolution = 16, Channels = 8, QwenChannels = 2048, CondChannels = 1024;
        private const string Baseline = "blip3d_ss_q8_0.gguf";

        internal static Tower Open(string file) =>
            Tower.FromGguf(CacheFiles.Path("gguf", file, "tools/convert_tower.py ss --type <type>"), Backend);

        internal static float[] Gaussian(int count, int seed) {
            var random = new System.Random(seed);
            var values = new float[count];
            for (int i = 0; i < count; i++) {
                double u = 1.0 - random.NextDouble(), v = random.NextDouble();
                values[i] = (float)(Math.Sqrt(-2.0 * Math.Log(u)) * Math.Cos(2.0 * Math.PI * v));
            }
            return values;
        }

        /// <summary>
        /// A single-image record: 2 structural tokens, the 8 x 8 image tokens of one view, 1 structural token and 6
        /// text tokens; 64 DINO tokens.
        /// </summary>
        private static ConditionRecord Record(List<Tensor> owned) {
            const int grid = 8, dinoTokens = 64;
            var keep = new List<bool>();
            var rc = new List<float>();
            for (int k = 0; k < 2 + grid * grid + 1; k++) {
                bool image = k >= 2 && k < 2 + grid * grid;
                int j = k - 2;
                keep.Add(image);
                rc.AddRange(image ? new[] { (j / grid + 0.5f) / grid, (j % grid + 0.5f) / grid } : new[] { -1f, -1f });
            }
            for (int k = 0; k < 6; k++) {
                keep.Add(true);
                rc.AddRange(new[] { -1f, -1f });
            }
            var qwen = new Tensor<float>(new TensorShape(1, keep.Count, QwenChannels), Gaussian(keep.Count * QwenChannels, 1));
            var dino = new Tensor<float>(new TensorShape(1, dinoTokens, CondChannels), Gaussian(dinoTokens * CondChannels, 2));
            owned.Add(qwen);
            owned.Add(dino);
            return ConditionRecord.ForImages(qwen, keep.ToArray(), rc.ToArray(), null, dino, new int[dinoTokens]);
        }

        private static float[] Velocity(string file, bool integerDotProducts) {
            var owned = new List<Tensor>();
            bool before = BlockQuant.IntegerDotProducts;
            BlockQuant.IntegerDotProducts = integerDotProducts;
            try {
                using var tower = Open(file);
                var (pair, conditional) = SyncTask.Run(tower.Conditioning.ExecuteAsync(Record(owned), sync: true));
                owned.Add(pair);
                owned.Add(conditional);
                var x = new Tensor<float>(new TensorShape(1, Channels, Resolution, Resolution, Resolution),
                    Gaussian(Channels * Resolution * Resolution * Resolution, 3));
                var t = new Tensor<float>(new TensorShape(1), new[] { 700f });
                owned.Add(x);
                owned.Add(t);
                var v = SyncTask.Run(tower.SparseStructureFlow.ExecuteAsync(x, t, conditional, sync: true));
                float[] values = v.DownloadToArray();
                Assert.That(values.All(float.IsFinite), $"{file}: the velocity has values that are not finite");
                return values;
            } finally {
                BlockQuant.IntegerDotProducts = before;
                owned.ForEach(o => o.Dispose());
            }
        }

        private static double RelativeError(float[] expected, float[] actual) {
            double e = 0, n = 0;
            for (int i = 0; i < expected.Length; i++) {
                e += (actual[i] - expected[i]) * (double)(actual[i] - expected[i]);
                n += expected[i] * (double)expected[i];
            }
            return Math.Sqrt(e / n);
        }

        /// <summary>
        /// The velocity of each file at t = 0.7 against the Q8_0 file with float products. The error is logged; the
        /// bounds only catch a broken file or kernel.
        /// </summary>
        [TestCase("blip3d_ss_q8_0.gguf", true, 0.02)]
        [TestCase("blip3d_ss_q4_k.gguf", false, 0.15)]
        [TestCase("blip3d_ss_q4_k.gguf", true, 0.15)]
        public void Velocity_IsCloseToQ8_0(string file, bool integerDotProducts, double bound) {
            float[] baseline = Velocity(Baseline, false);
            float[] values = Velocity(file, integerDotProducts);
            double error = RelativeError(baseline, values);
            Debug.Log($"{file}, integer dot products {integerDotProducts}: relative RMS error {error:F4} against Q8_0 " +
                $"(velocity RMS {Math.Sqrt(baseline.Average(v => (double)v * v)):F3})");
            Assert.That(error, Is.LessThan(bound));
        }

        /// <summary>The GPU time of each layer type in one velocity call with the CFG pair (batch 2).</summary>
        [Explicit("Profiling: waits for the GPU after each layer.")]
        [TestCase("blip3d_ss_q4_k.gguf")]
        public void Flow_Profile(string file) {
            var owned = new List<Tensor>();
            try {
                using var tower = Open(file);
                var (pair, conditional) = SyncTask.Run(tower.Conditioning.ExecuteAsync(Record(owned), sync: true));
                owned.Add(pair);
                owned.Add(conditional);
                var x = new Tensor<float>(new TensorShape(1, Channels, Resolution, Resolution, Resolution),
                    Gaussian(Channels * Resolution * Resolution * Resolution, 3));
                var t = new Tensor<float>(new TensorShape(1), new[] { 700f });
                owned.Add(x);
                owned.Add(t);
                var layers = tower.SparseStructureFlow.Profile(x, t, pair);
                Debug.Log($"{file} profile, total {layers.Sum(l => l.Milliseconds):F0} ms:\n" +
                    string.Join("\n", layers.Select(l => $"  {l.Layer}: {l.Milliseconds:F1} ms in {l.Count} layers")));
            } finally {
                owned.ForEach(o => o.Dispose());
            }
        }

        /// <summary>A full sample with the released image preset: 24 steps, CFG 7.5 inside the interval.</summary>
        [TestCase("blip3d_ss_q4_k.gguf")]
        public void Sample_IsFinite(string file) {
            var owned = new List<Tensor>();
            try {
                using var tower = Open(file);
                var noise = new Tensor<float>(new TensorShape(1, Channels, Resolution, Resolution, Resolution),
                    Gaussian(Channels * Resolution * Resolution * Resolution, 4));
                owned.Add(noise);
                var record = Record(owned);
                // The first sample loads the weights and compiles the shaders.
                var warm = new StageParams(2, 7.5f, 0.7f, (0.0, 1.0), 5f);
                owned.Add(SyncTask.Run(tower.SampleSparseStructureAsync(record, noise, warm, sync: true)));
                var watch = Stopwatch.StartNew();
                var steps = new List<long>();
                var latent = SyncTask.Run(tower.SampleSparseStructureAsync(record, noise, StageParams.ImageSparseStructure,
                    (i, x) => { x.ReadbackAndClone().Dispose(); steps.Add(watch.ElapsedMilliseconds); }, sync: true));
                owned.Add(latent);
                float[] values = latent.DownloadToArray();
                Debug.Log($"{file}: 24 steps in {watch.ElapsedMilliseconds} ms; step ends at {string.Join(", ", steps)} ms");
                Assert.That(values.All(float.IsFinite));
                tower.Unload();
                Decode(latent, file);
            } finally {
                owned.ForEach(o => o.Dispose());
            }
        }

        /// <summary>
        /// Decodes the latent with the converted TRELLIS decoder (tools/convert_ss_decoder.py), if it is there, and
        /// writes the voxels to .cache/real as a Wavefront OBJ file and a PNG picture. Returns the voxels, or null without
        /// the decoder.
        /// </summary>
        internal static VoxelGrid Decode(Tensor<float> latent, string file) {
            string path = System.IO.Path.Combine(CacheFiles.Root, "gguf", Decoder);
            if (!System.IO.File.Exists(path)) {
                Debug.Log($"{path} is missing: not decoded. Run tools/convert_ss_decoder.py.");
                return null;
            }
            using var decoder = SparseStructureDecoder.FromGguf(path, Resolution, Backend);
            // The first run uploads the weights and compiles the shaders.
            decoder.DecodeAsync(latent, sync: true).Wait();
            var watch = Stopwatch.StartNew();
            var grid = decoder.DecodeAsync(latent, sync: true).Result;
            Debug.Log($"{file}: decoded {grid.Count} of {grid.Resolution * grid.Resolution * grid.Resolution} cells in {watch.ElapsedMilliseconds} ms");
            Assert.That(grid.Count, Is.GreaterThan(0));
            string obj = System.IO.Path.Combine(CacheFiles.Root, "real", System.IO.Path.GetFileNameWithoutExtension(file) + "_voxels.obj");
            System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(obj));
            var mesh = grid.ToMesh();
            ObjFile.Write(obj, mesh);
            MeshPreview.Render(mesh, System.IO.Path.ChangeExtension(obj, ".png"));
            UnityEngine.Object.DestroyImmediate(mesh);
            Debug.Log($"Wrote {obj}");
            return grid;
        }

        private const string Decoder = "trellis_ss_dec_f16.gguf";

        [Test]
        public void Decoder_RunsAtFullSize() {
            string path = CacheFiles.Path("gguf", Decoder, "tools/convert_ss_decoder.py");
            using var decoder = SparseStructureDecoder.FromGguf(path, Resolution, Backend);
            using var latent = new Tensor<float>(new TensorShape(1, Channels, Resolution, Resolution, Resolution),
                Gaussian(Channels * Resolution * Resolution * Resolution, 5));
            var (logits, _) = decoder.ExecuteAsync(latent, sync: true).Result;
            Assert.That(logits.shape, Is.EqualTo(new TensorShape(1, 1, 64, 64, 64)));
            using var values = logits.ReadbackAndClone();
            float[] v = values.DownloadToArray();
            Assert.That(v.All(float.IsFinite));
            var watch = Stopwatch.StartNew();
            decoder.DecodeAsync(latent, sync: true).Wait();
            Debug.Log($"Decoder: {watch.ElapsedMilliseconds} ms; logits from {v.Min():g3} to {v.Max():g3}, {v.Count(x => x > 0)} of {v.Length} above 0");
        }
    }
}
