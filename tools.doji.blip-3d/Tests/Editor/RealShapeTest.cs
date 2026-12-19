using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine.TestTools;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The converted shape tower (tools/convert_tower.py shape) after the real text conditioning and sparse structure
    /// stage: a caption to the shape latent of its voxels, its mesh, and, when the texture tower and decoder are there,
    /// the texture latent and the PBR attributes of the mesh. Ignored when a file is missing.
    /// </summary>
    public class RealShapeTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private const int Resolution = 16, Channels = 8, ShapeChannels = 32;
        private const string Caption = "a red chair";

        private static Tower OpenShape(string file) =>
            Tower.FromGguf(CacheFiles.Path("gguf", file, "tools/fetch_tower.py shape, then tools/convert_tower.py shape --type <type>"), Backend);

        /// <summary>
        /// The time of one velocity call of the shape flow at the size of a picture of a detailed object: 6157 voxels and
        /// 1948 conditioning tokens, with the CFG pair (batch 2) and without, then the GPU time of each layer type.
        /// </summary>
        [Explicit("Profiling: long runs on random inputs.")]
        [Test, Timeout(1800000)]
        public void Flow_Profile([Values("blip3d_shape_q4_k.gguf", "blip3d_shape_q8_0.gguf")] string file, [Values] bool integerAttention) {
            const int voxels = 6157, tokens = 1948;
            bool before = Tower.IntegerAttention;
            Tower.IntegerAttention = integerAttention;
            try {
                Profile(file, voxels, tokens, integerAttention);
            } finally {
                Tower.IntegerAttention = before;
            }
        }

        private static void Profile(string file, int voxels, int tokens, bool integerAttention) {
            using var tower = OpenShape(file);
            using var x = new Tensor<float>(new TensorShape(1, voxels, ShapeChannels), RealSparseStructureTest.Gaussian(voxels * ShapeChannels, 0));
            using var t = new Tensor<float>(new TensorShape(1), new[] { 700f });
            using var coords = new Tensor<float>(new TensorShape(voxels, 3),
                Enumerable.Range(0, voxels).SelectMany(i => new[] { (float)(i / 1024), i / 32 % 32, i % 32 }).ToArray());
            foreach (int batch in new[] { 2, 1 }) {
                using var cond = new Tensor<float>(new TensorShape(batch, tokens, tower.Config.CondChannels),
                    RealSparseStructureTest.Gaussian(batch * tokens * tower.Config.CondChannels, 1));
                var times = new List<long>();
                // The first run uploads the weights and compiles the kernels.
                for (int i = 0; i < 4; i++) {
                    var watch = Stopwatch.StartNew();
                    float[] v = SyncTask.Run(tower.StructuredLatentFlow.ExecuteAsync(x, coords, t, cond, sync: true)).DownloadToArray();
                    times.Add(watch.ElapsedMilliseconds);
                    Assert.That(v.All(float.IsFinite));
                }
                Debug.Log($"PROFILE {file}, integer attention {integerAttention}, batch {batch}: runs of {string.Join(", ", times)} ms");
                var layers = tower.StructuredLatentFlow.Profile();
                Debug.Log($"PROFILE batch {batch} by layer, total {layers.Sum(l => l.Milliseconds):F0} ms:\n" +
                    string.Join("\n", layers.Select(l => $"  {l.Layer}: {l.Milliseconds:F1} ms in {l.Count} layers")));
            }
        }

        /// <summary>
        /// The whole text-to-3D cascade on the caption. Saves the decoded voxels for <see cref="RealMeshTest"/>, then
        /// writes its mesh and GLB file to .cache/real.
        /// </summary>
        [UnityTest]
        public IEnumerator Caption_GivesAShapeLatent([Values(ShapeTowerFile)] string file) {
            var (shape, texture) = Generate(Caption, () => {
                using var encoder = QwenEncoder.FromSingleFile(QwenEncoder.DefaultModelId, QwenEncoder.DefaultFile, Backend);
                return SyncTask.Run(encoder.EncodeTextAsync(Caption, sync: true));
            }, StageParams.TextSparseStructure, StageParams.TextTexture, file);
            if (shape == null) {
                yield break;
            }
            VoxelCache.Save(RealMeshTest.Stem(Caption) + ".voxels", shape, texture);
            yield return RealMeshTest.Write(Caption, shape, texture);
        }

        /// <summary>
        /// The cascade from the record of <paramref name="encode"/>: the decoded shape, and its texture when the texture
        /// files are there. <paramref name="name"/> names the files in .cache/real.
        /// </summary>
        internal static (ShapeVoxels shape, TextureVoxels texture) Generate(string name, System.Func<ConditionRecord> encode,
            StageParams structureParams, StageParams textureParams, string file = ShapeTowerFile) {
            string stem = "shape_" + name.Replace(' ', '_');
            var owned = new List<Tensor>();
            try {
                using var shape = OpenShape(file);
                var record = encode();
                owned.Add(record.Qwen);
                if (record.Dino != null) {
                    owned.Add(record.Dino);
                }
                Tensor<float> structure;
                using (var tower = RealSparseStructureTest.Open("blip3d_ss_q4_k.gguf")) {
                    var noise = new Tensor<float>(new TensorShape(1, Channels, Resolution, Resolution, Resolution),
                        RealSparseStructureTest.Gaussian(Channels * Resolution * Resolution * Resolution, 0));
                    owned.Add(noise);
                    structure = SyncTask.Run(tower.SampleSparseStructureAsync(record, noise, structureParams, sync: true));
                    owned.Add(structure);
                }
                var voxels = RealSparseStructureTest.Decode(structure, stem);
                if (voxels == null) {
                    Assert.Ignore("The sparse structure decoder is missing.");
                }

                var shapeNoise = new Tensor<float>(new TensorShape(1, voxels.Count, ShapeChannels),
                    RealSparseStructureTest.Gaussian(voxels.Count * ShapeChannels, 1));
                owned.Add(shapeNoise);
                var watch = Stopwatch.StartNew();
                var steps = new List<long>();
                var latent = SyncTask.Run(shape.SampleShapeAsync(record, voxels, shapeNoise, StageParams.Shape,
                    (i, x) => { x.ReadbackAndClone().Dispose(); steps.Add(watch.ElapsedMilliseconds); }, sync: true));
                owned.Add(latent);
                float[] values = latent.DownloadToArray();
                double mean = values.Average(), std = System.Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
                Debug.Log($"{file}: {voxels.Count} voxels, {StageParams.Shape.Steps} steps in {watch.ElapsedMilliseconds} ms " +
                          $"(with the upload); step ends at {string.Join(", ", steps)} ms; latent mean {mean:F3}, std {std:F3}");
                Assert.That(values.All(float.IsFinite));
                Assert.That(std, Is.InRange(0.2, 5.0));

                shape.Unload();
                var f16 = DecodeShape(latent, voxels, stem, "trellis2_shape_dec_f16.gguf");
                var q8 = DecodeShape(latent, voxels, stem + "_q8_0", "trellis2_shape_dec_q8_0.gguf");
                if (f16 != null && q8 != null) {
                    CompareDecoders(f16, q8);
                }
                return (f16, f16 != null ? Texture(record, voxels, latent, f16, textureParams, owned) : null);
            } finally {
                owned.ForEach(o => o.Dispose());
            }
        }

        /// <summary>The shape tower in Q8_0. Q4_K is smaller and takes the same time, but it moves the latent far from that
        /// of Q8_0 (see <see cref="RealFlowTest"/>).</summary>
        internal const string ShapeTowerFile = "blip3d_shape_q8_0.gguf";
        private const string TextureTowerFile = "blip3d_tex_q4_k.gguf";

        /// <summary>
        /// The texture stage on the shape: the texture tower (tools/convert_tower.py tex) samples the texture latent with
        /// the preset of the modality, then the texture decoder (tools/convert_shape_decoder.py --decoder tex) gives the attributes
        /// of the voxels of <paramref name="shape"/>, in float16 and in Q8_0. Writes the colored mesh to .cache/real.
        /// </summary>
        private static TextureVoxels Texture(ConditionRecord record, VoxelGrid voxels, Tensor<float> shapeLatent, ShapeVoxels shape,
            StageParams parameters, List<Tensor> owned) {
            string towerPath = System.IO.Path.Combine(CacheFiles.Root, "gguf", TextureTowerFile);
            string f16Path = System.IO.Path.Combine(CacheFiles.Root, "gguf", "trellis2_tex_dec_f16.gguf");
            string q8Path = System.IO.Path.Combine(CacheFiles.Root, "gguf", "trellis2_tex_dec_q8_0.gguf");
            if (!System.IO.File.Exists(towerPath) || !System.IO.File.Exists(f16Path)) {
                Debug.Log($"{towerPath} or {f16Path} is missing: no texture. Run tools/fetch_tower.py tex, tools/convert_tower.py tex " +
                          "and tools/convert_shape_decoder.py --decoder tex.");
                return null;
            }
            Tensor<float> latent;
            using (var tower = Tower.FromGguf(towerPath, Backend)) {
                int channels = tower.Config.OutChannels;
                var noise = new Tensor<float>(new TensorShape(1, voxels.Count, channels),
                    RealSparseStructureTest.Gaussian(voxels.Count * channels, 2));
                owned.Add(noise);
                var watch = Stopwatch.StartNew();
                latent = SyncTask.Run(tower.SampleTextureAsync(record, voxels, shapeLatent, noise, parameters, sync: true));
                owned.Add(latent);
                float[] values = latent.DownloadToArray();
                double mean = values.Average(), std = System.Math.Sqrt(values.Average(v => (v - mean) * (v - mean)));
                Debug.Log($"{TextureTowerFile}: {parameters.Steps} steps in {watch.ElapsedMilliseconds} ms (with the upload); " +
                          $"latent mean {mean:F3}, std {std:F3}");
                Assert.That(values.All(float.IsFinite));
                Assert.That(std, Is.InRange(0.2, 5.0));
            }

            TextureVoxels DecodeTexture(string path) {
                using var decoder = TextureDecoder.FromGguf(path, Backend);
                var watch = Stopwatch.StartNew();
                var output = SyncTask.Run(decoder.DecodeAsync(latent, voxels, shape, sync: true));
                Debug.Log($"{System.IO.Path.GetFileName(path)}: decoded the attributes of {output.Count} voxels in {watch.ElapsedMilliseconds} ms (with the upload)");
                Assert.That(output.Coords, Is.EqualTo(shape.Coords));
                Assert.That(output.Features.All(float.IsFinite));
                return output;
            }

            var texture = DecodeTexture(f16Path);
            var names = new[] { "red", "green", "blue", "metallic", "roughness", "alpha" };
            var means = new double[texture.Channels];
            for (int n = 0; n < texture.Count; n++) {
                for (int c = 0; c < texture.Channels; c++) {
                    means[c] += texture.Features[n * texture.Channels + c] / texture.Count;
                }
            }
            Debug.Log("Mean attributes: " + string.Join(", ", names.Select((name, c) => $"{name} {means[c]:F3}")));
            if (System.IO.File.Exists(q8Path)) {
                var q8 = DecodeTexture(q8Path);
                double sum = 0, max = 0;
                for (int i = 0; i < q8.Features.Length; i++) {
                    double d = System.Math.Abs(q8.Features[i] - texture.Features[i]);
                    sum += d;
                    max = System.Math.Max(max, d);
                }
                Debug.Log($"Q8_0 texture decoder against float16: attributes differ by {sum / q8.Features.Length:G3} on average, {max:G3} at most");
                Assert.That(sum / q8.Features.Length, Is.LessThan(0.02));
            }

            return texture;
        }

        /// <summary>
        /// Decodes the shape latent with a converted TRELLIS.2 decoder (tools/convert_shape_decoder.py), if it is
        /// there, and writes the mesh to .cache/real as a Wavefront OBJ file and a PNG picture. Returns the decoder's
        /// output, or null without the file.
        /// </summary>
        internal static ShapeVoxels DecodeShape(Tensor<float> latent, VoxelGrid voxels, string file, string decoderFile) {
            string path = System.IO.Path.Combine(CacheFiles.Root, "gguf", decoderFile);
            if (!System.IO.File.Exists(path)) {
                Debug.Log($"{path} is missing: not decoded. Run tools/convert_shape_decoder.py.");
                return null;
            }
            using var decoder = ShapeDecoder.FromGguf(path, Backend);
            var watch = Stopwatch.StartNew();
            var output = SyncTask.Run(decoder.DecodeAsync(latent, voxels, sync: true));
            var counts = output.Subdivisions.Counts;
            long decode = watch.ElapsedMilliseconds;
            watch.Restart();
            var (vertices, triangles) = FlexibleDualGrid.Extract(output);
            Debug.Log($"{decoderFile}: decoded {voxels.Count} -> {string.Join(" -> ", counts)} voxels in {decode} ms (with the upload), " +
                      $"mesh of {triangles.Length / 3} triangles in {watch.ElapsedMilliseconds} ms");
            Assert.That(output.Features.All(float.IsFinite));
            Assert.That(triangles.Length, Is.GreaterThan(0));
            var mesh = FlexibleDualGrid.ToMesh(output);
            string obj = System.IO.Path.Combine(CacheFiles.Root, "real", file + "_mesh.obj");
            System.IO.Directory.CreateDirectory(System.IO.Path.GetDirectoryName(obj));
            ObjFile.Write(obj, mesh);
            MeshPreview.Render(mesh, System.IO.Path.ChangeExtension(obj, ".png"));
            UnityEngine.Object.DestroyImmediate(mesh);
            Debug.Log($"Wrote {obj}");
            return output;
        }

        /// <summary>
        /// The Q8_0 decoder against the float16 one, in what the mesh uses: nearly the same voxels (a subdivision logit
        /// near 0 can flip), nearly the same intersected edges (the sign of outputs 3 to 5), and dual vertices that
        /// move by a small part of a voxel (2 sigmoid(h) - 0.5 of outputs 0 to 2).
        /// </summary>
        private static void CompareDecoders(ShapeVoxels f16, ShapeVoxels q8) {
            var index = new Dictionary<(int, int, int), int>(f16.Count);
            for (int n = 0; n < f16.Count; n++) {
                index[(f16.Coords[3 * n], f16.Coords[3 * n + 1], f16.Coords[3 * n + 2])] = n;
            }
            int shared = 0, edges = 0, sameEdges = 0;
            double shift = 0, maxShift = 0;
            int c = f16.Channels;
            for (int n = 0; n < q8.Count; n++) {
                if (!index.TryGetValue((q8.Coords[3 * n], q8.Coords[3 * n + 1], q8.Coords[3 * n + 2]), out int m)) {
                    continue;
                }
                shared++;
                for (int i = 0; i < 3; i++) {
                    double d = System.Math.Abs(2 * Sigmoid(q8.Features[n * c + i]) - 2 * Sigmoid(f16.Features[m * c + i]));
                    shift += d;
                    maxShift = System.Math.Max(maxShift, d);
                    edges++;
                    if (q8.Features[n * c + 3 + i] > 0 == f16.Features[m * c + 3 + i] > 0) {
                        sameEdges++;
                    }
                }
            }
            double meanShift = shift / System.Math.Max(1, edges), agreement = (double)sameEdges / System.Math.Max(1, edges);
            Debug.Log($"Q8_0 against float16: {q8.Count} and {f16.Count} voxels, {shared} shared; intersected edges agree {agreement:P2}; " +
                $"dual vertices move {meanShift:G3} voxel on average, {maxShift:G3} at most");
            Assert.That(shared, Is.GreaterThan(0.98 * System.Math.Max(f16.Count, q8.Count)));
            Assert.That(agreement, Is.GreaterThan(0.98));
            Assert.That(meanShift, Is.LessThan(0.05));
        }

        private static double Sigmoid(float x) => 1 / (1 + System.Math.Exp(-x));
    }
}
