using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using NUnit.Framework;
using Unity.InferenceEngine;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The shape flow on the real conditioning, voxels and latent of the picture of <see cref="RealImageTest"/>: how far
    /// quantized weights, integer products and integer attention move the velocity. The inputs are sampled once and
    /// kept in .cache/real.
    /// </summary>
    public class RealFlowTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private const string Q4 = "blip3d_shape_q4_k.gguf", Q8 = RealShapeTest.ShapeTowerFile;
        private const int Channels = 32;

        private static string InputsPath => Path.Combine(CacheFiles.Root, "real", RealImageTest.Picture + ".flow");

        /// <summary>The conditioning pair (2, tokens, channels), the voxels (N, 3) and the latent (1, N, 32).</summary>
        internal sealed class Inputs {
            public int Tokens, Voxels;
            public float[] Cond, Coords, Latent;

            public static Inputs Load(string path) {
                using var reader = new BinaryReader(File.OpenRead(path));
                var inputs = new Inputs { Tokens = reader.ReadInt32(), Voxels = reader.ReadInt32() };
                float[] Read() => MemoryMarshal.Cast<byte, float>(reader.ReadBytes(reader.ReadInt32())).ToArray();
                (inputs.Cond, inputs.Coords, inputs.Latent) = (Read(), Read(), Read());
                return inputs;
            }

            public void Save(string path) {
                using var writer = new BinaryWriter(File.Create(path));
                writer.Write(Tokens);
                writer.Write(Voxels);
                foreach (var values in new[] { Cond, Coords, Latent }) {
                    writer.Write(4 * values.Length);
                    writer.Write(MemoryMarshal.AsBytes(new ReadOnlySpan<float>(values)).ToArray());
                }
            }
        }

        internal static Inputs GetInputs() {
            if (File.Exists(InputsPath)) {
                return Inputs.Load(InputsPath);
            }
            var owned = new List<Tensor>();
            try {
                var record = RealImageTest.Encode(owned);
                VoxelGrid voxels;
                using (var tower = RealSparseStructureTest.Open("blip3d_ss_q4_k.gguf"))
                using (var noise = new Tensor<float>(new TensorShape(1, 8, 16, 16, 16), RealSparseStructureTest.Gaussian(8 * 16 * 16 * 16, 0)))
                using (var structure = SyncTask.Run(tower.SampleSparseStructureAsync(record, noise, StageParams.ImageSparseStructure, sync: true))) {
                    voxels = RealSparseStructureTest.Decode(structure, "flow_inputs");
                }
                if (voxels == null) {
                    Assert.Ignore("The sparse structure decoder is missing.");
                }
                using (var tower = Open(Q8)) {
                    var (pair, conditional) = SyncTask.Run(tower.Conditioning.ExecuteAsync(record, sync: true));
                    owned.Add(pair);
                    owned.Add(conditional);
                    using var noise = new Tensor<float>(new TensorShape(1, voxels.Count, Channels), RealSparseStructureTest.Gaussian(voxels.Count * Channels, 1));
                    using var latent = SyncTask.Run(tower.SampleShapeAsync(record, voxels, noise, StageParams.Shape,
                        (i, x) => Debug.Log($"Step {i} at {DateTime.Now:HH:mm:ss}"), sync: true));
                    var inputs = new Inputs {
                        Tokens = pair.shape[1], Voxels = voxels.Count, Cond = pair.DownloadToArray(), Latent = latent.DownloadToArray(),
                        Coords = voxels.Cells.SelectMany(c => new float[] { c.x, c.y, c.z }).ToArray(),
                    };
                    inputs.Save(InputsPath);
                    return inputs;
                }
            } finally {
                owned.ForEach(o => o.Dispose());
            }
        }

        private static Tower Open(string file) => Tower.FromGguf(CacheFiles.Path("gguf", file, "tools/convert_tower.py shape --type <type>"), Backend);

        /// <summary>The velocities of the CFG pair at each time, on the latent mixed with noise.</summary>
        private static List<float[]> Velocities(Inputs inputs, string file, bool integerProducts, bool integerAttention, float[] times) {
            bool products = BlockQuant.IntegerDotProducts, attention = Tower.IntegerAttention;
            BlockQuant.IntegerDotProducts = integerProducts;
            Tower.IntegerAttention = integerAttention;
            try {
                using var tower = Open(file);
                using var cond = new Tensor<float>(new TensorShape(2, inputs.Tokens, inputs.Cond.Length / 2 / inputs.Tokens), inputs.Cond);
                using var coords = new Tensor<float>(new TensorShape(inputs.Voxels, 3), inputs.Coords);
                float[] noise = RealSparseStructureTest.Gaussian(inputs.Latent.Length, 5);
                var result = new List<float[]>();
                foreach (float time in times) {
                    using var x = new Tensor<float>(new TensorShape(1, inputs.Voxels, Channels), inputs.Latent.Zip(noise, (l, n) => (1 - time) * l + time * n).ToArray());
                    using var t = new Tensor<float>(new TensorShape(1), new[] { 1000 * time });
                    result.Add(SyncTask.Run(tower.StructuredLatentFlow.ExecuteAsync(x, coords, t, cond, sync: true)).DownloadToArray());
                }
                return result;
            } finally {
                BlockQuant.IntegerDotProducts = products;
                Tower.IntegerAttention = attention;
            }
        }

        internal static VoxelGrid Grid(Inputs inputs) {
            const int resolution = 32;
            var occupied = new bool[resolution * resolution * resolution];
            for (int i = 0; i < inputs.Voxels; i++) {
                occupied[((int)inputs.Coords[3 * i] * resolution + (int)inputs.Coords[3 * i + 1]) * resolution + (int)inputs.Coords[3 * i + 2]] = true;
            }
            var voxels = new VoxelGrid(resolution, occupied);
            Assert.That(voxels.Cells.SelectMany(c => new float[] { c.x, c.y, c.z }), Is.EqualTo(inputs.Coords));
            return voxels;
        }

        /// <summary>
        /// Samples the texture stage on the cached shape latent with each variant, from the same noise, and compares the
        /// latents and the decoded attributes with those of Q8_0 weights and float32 arithmetic. The last variant has other
        /// noise: it shows how much two valid textures differ. Writes a picture of each mesh to .cache/real.
        /// </summary>
        [Explicit("Samples the texture stage four times.")]
        [Test, Timeout(3600000)]
        public void TextureLatents_OfEachVariant() {
            const string q4 = "blip3d_tex_q4_k.gguf", q8 = "blip3d_tex_q8_0.gguf";
            var inputs = GetInputs();
            var voxels = Grid(inputs);
            var variants = new (string name, string file, bool integer, int seed)[] {
                ("q8_0_float", q8, false, 2), ("q8_0_integer", q8, true, 2), ("q4_k_integer", q4, true, 2), ("q8_0_other_noise", q8, true, 3),
            };
            var names = new[] { "red", "green", "blue", "metallic", "roughness", "alpha" };
            bool products = BlockQuant.IntegerDotProducts, attention = Tower.IntegerAttention;
            var owned = new List<Tensor>();
            float[] referenceLatent = null, reference = null;
            try {
                var record = RealImageTest.Encode(owned);
                var shapeLatent = new Tensor<float>(new TensorShape(1, voxels.Count, Channels), inputs.Latent);
                owned.Add(shapeLatent);
                var shape = RealShapeTest.DecodeShape(shapeLatent, voxels, "texture_variants", "trellis2_shape_dec_q8_0.gguf");
                foreach (var (name, file, integer, seed) in variants) {
                    BlockQuant.IntegerDotProducts = integer;
                    Tower.IntegerAttention = integer;
                    Tensor<float> latent;
                    var watch = Stopwatch.StartNew();
                    using (var tower = Tower.FromGguf(CacheFiles.Path("gguf", file, "tools/convert_tower.py tex --type <type>"), Backend)) {
                        int channels = tower.Config.OutChannels;
                        using var noise = new Tensor<float>(new TensorShape(1, voxels.Count, channels), RealSparseStructureTest.Gaussian(voxels.Count * channels, seed));
                        latent = SyncTask.Run(tower.SampleTextureAsync(record, voxels, shapeLatent, noise, StageParams.ImageTexture, sync: true));
                    }
                    owned.Add(latent);
                    float[] values = latent.DownloadToArray();
                    referenceLatent ??= values;
                    long milliseconds = watch.ElapsedMilliseconds;
                    // One decoder for all variants, with the float32 arithmetic of the reference.
                    BlockQuant.IntegerDotProducts = false;
                    TextureVoxels texture;
                    using (var decoder = TextureDecoder.FromGguf(CacheFiles.Path("gguf", "trellis2_tex_dec_q8_0.gguf", "tools/convert_shape_decoder.py --decoder tex"), Backend)) {
                        texture = SyncTask.Run(decoder.DecodeAsync(latent, voxels, shape, sync: true));
                    }
                    reference ??= texture.Features;
                    var difference = new double[names.Length];
                    var mean = new double[names.Length];
                    for (int i = 0; i < reference.Length; i++) {
                        difference[i % names.Length] += Math.Abs(texture.Features[i] - reference[i]) / texture.Count;
                        mean[i % names.Length] += texture.Features[i] / texture.Count;
                    }
                    Debug.Log($"TEXTURE {name}: {milliseconds} ms, latent relative RMS error {RelativeError(referenceLatent, values):F4}; mean absolute difference (mean) " +
                        string.Join(", ", names.Select((n, c) => $"{n} {difference[c]:F4} ({mean[c]:F3})")));
                    var mesh = FlexibleDualGrid.ToMesh(shape, texture);
                    MeshPreview.Render(mesh, Path.Combine(CacheFiles.Root, "real", $"texture_{name}.png"));
                    UnityEngine.Object.DestroyImmediate(mesh);
                }
            } finally {
                BlockQuant.IntegerDotProducts = products;
                Tower.IntegerAttention = attention;
                owned.ForEach(o => o.Dispose());
            }
        }

        /// <summary>
        /// Samples the whole shape stage from the same voxels and noise with each variant, and compares the latents with
        /// the one of Q8_0 weights and float32 arithmetic. Writes a picture of each mesh to .cache/real.
        /// </summary>
        [Explicit("Samples the shape stage four times.")]
        [Test, Timeout(3600000)]
        public void ShapeLatents_OfEachVariant() {
            var inputs = GetInputs();
            var voxels = Grid(inputs);
            var variants = new (string name, string file, bool integer)[] {
                ("q8_0_float", Q8, false), ("q8_0_integer", Q8, true), ("q4_k_float", Q4, false), ("q4_k_integer", Q4, true),
            };
            bool products = BlockQuant.IntegerDotProducts, attention = Tower.IntegerAttention;
            var owned = new List<Tensor>();
            float[] reference = null;
            try {
                var record = RealImageTest.Encode(owned);
                foreach (var (name, file, integer) in variants) {
                    // The reference is float32 throughout. Q4_K with float32 attention keeps the integer products that it ships with.
                    BlockQuant.IntegerDotProducts = integer || file == Q4;
                    Tower.IntegerAttention = integer;
                    Tensor<float> latent;
                    using (var tower = Open(file))
                    using (var noise = new Tensor<float>(new TensorShape(1, voxels.Count, Channels), RealSparseStructureTest.Gaussian(voxels.Count * Channels, 1))) {
                        latent = SyncTask.Run(tower.SampleShapeAsync(record, voxels, noise, StageParams.Shape, sync: true));
                    }
                    owned.Add(latent);
                    float[] values = latent.DownloadToArray();
                    reference ??= values;
                    Debug.Log($"LATENT {name}: relative RMS error {RelativeError(reference, values):F4}");
                    RealShapeTest.DecodeShape(latent, voxels, "variant_" + name, "trellis2_shape_dec_q8_0.gguf");
                }
            } finally {
                BlockQuant.IntegerDotProducts = products;
                Tower.IntegerAttention = attention;
                owned.ForEach(o => o.Dispose());
            }
        }

        internal static double RelativeError(float[] expected, float[] actual) {
            double difference = 0, norm = 0;
            for (int i = 0; i < expected.Length; i++) {
                difference += Math.Pow(actual[i] - expected[i], 2);
                norm += Math.Pow(expected[i], 2);
            }
            return Math.Sqrt(difference / norm);
        }

        /// <summary>The conditional half of a pair, and the guided velocity before the rescale.</summary>
        private static (float[] conditional, float[] guided) Split(float[] pair) {
            int n = pair.Length / 2;
            float cfg = StageParams.Shape.Cfg;
            return (pair.Take(n).ToArray(), Enumerable.Range(0, n).Select(i => cfg * pair[i] + (1 - cfg) * pair[n + i]).ToArray());
        }

        /// <summary>
        /// Integer attention must add less error to the Q8_0 weights, which the cascade uses, than Q4_K weights do.
        /// </summary>
        [Test, Timeout(1800000)]
        public void IntegerAttention_AddsLessErrorThanTheWeights() {
            var inputs = GetInputs();
            var times = new[] { 0.95f, 0.7f, 0.3f };
            var reference = Velocities(inputs, Q8, false, false, times);
            var variants = new (string name, string file, bool products, bool attention)[] {
                ("Q8_0, integer products", Q8, true, false),
                ("Q8_0, integer products and attention", Q8, true, true),
                ("Q4_K, integer products", Q4, true, false),
                ("Q4_K, integer products and attention", Q4, true, true),
            };
            var errors = new List<double[]>();
            foreach (var (name, file, products, attention) in variants) {
                var velocities = Velocities(inputs, file, products, attention, times);
                var row = new double[times.Length];
                for (int i = 0; i < times.Length; i++) {
                    var (conditional, guided) = Split(reference[i]);
                    var (c, g) = Split(velocities[i]);
                    row[i] = RelativeError(conditional, c);
                    Debug.Log($"ERROR {name}, t = {times[i]}: conditional {row[i]:F4}, guided {RelativeError(guided, g):F4}");
                }
                errors.Add(row);
            }
            for (int i = 0; i < times.Length; i++) {
                Assert.That(errors[1][i], Is.LessThan(errors[2][i]), $"t = {times[i]}");
            }
        }
    }
}
