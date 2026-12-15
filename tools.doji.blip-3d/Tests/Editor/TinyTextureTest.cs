using System.Collections.Generic;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The texture tower against the upstream code: a tiny random TRELLIS.2 <c>SLatFlowModel</c> that reads the noisy
    /// texture latent and the shape latent of the voxels, its velocity, and blip3d's <c>sample_tex</c> loop.
    /// tools/tiny_pipelines/make_tiny_tex.py writes the file and the data.
    /// </summary>
    public class TinyTextureTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private const int Resolution = 8, Channels = 8, QwenChannels = 48, CondChannels = 64;
        private const string File = "tiny_blip3d_tex.gguf";
        private static readonly StageParams Sampler = new(6, 3f, 0.7f, (0.6, 1.0), 5f);

        private static Tower Open() => Tower.FromSingleFile(TinyModels.SparseStructure, File, Backend);

        private static VoxelGrid Voxels() {
            float[] coords = TestUtils.LoadFromFile("tiny_tex_coords");
            var occupied = new bool[Resolution * Resolution * Resolution];
            for (int n = 0; n < coords.Length; n += 3) {
                occupied[((int)coords[n] * Resolution + (int)coords[n + 1]) * Resolution + (int)coords[n + 2]] = true;
            }
            var grid = new VoxelGrid(Resolution, occupied);
            Assert.That(grid.Count, Is.EqualTo(coords.Length / 3));
            return grid;
        }

        /// <summary>A record of the reference data of make_tiny_ss.py, which make_tiny_tex.py reads.</summary>
        private static ConditionRecord Record(string name, List<Tensor> owned) {
            string p = $"tiny_ss_{name}_";
            bool[] keep = TestUtils.LoadBools(p + "qwen_keep");
            var qwen = TestUtils.LoadTensor(p + "qwen", new TensorShape(1, keep.Length, QwenChannels));
            owned.Add(qwen);
            if (name == "text") {
                return ConditionRecord.ForText(qwen);
            }
            int[] dinoViews = TestUtils.LoadInts(p + "dino_views");
            var dino = TestUtils.LoadTensor(p + "dino", new TensorShape(1, dinoViews.Length, CondChannels));
            owned.Add(dino);
            return ConditionRecord.ForImages(qwen, keep, TestUtils.LoadFromFile(p + "qwen_rc"), null, dino, dinoViews);
        }

        [Test]
        public void Config_ComesFromTheFile() {
            using var tower = Open();
            Assert.That(tower.Config.Kind, Is.EqualTo(TowerKind.Texture));
            Assert.That(tower.StructuredLatentFlow, Is.Not.Null);
            Assert.That((tower.Config.InChannels, tower.Config.OutChannels), Is.EqualTo((2 * Channels, Channels)));
        }

        /// <summary>One velocity with the conditional tokens of the text record, alone and as the first half of the CFG pair.</summary>
        [Test]
        public void Flow_MatchesTrellis2() {
            var owned = new List<Tensor>();
            try {
                using var tower = Open();
                var grid = Voxels();
                var (pair, conditional) = SyncTask.Run(tower.Conditioning.ExecuteAsync(Record("text", owned), sync: true));
                owned.Add(pair);
                owned.Add(conditional);
                var x = TestUtils.LoadTensor("tiny_tex_x", new TensorShape(1, grid.Count, Channels));
                var shape = TestUtils.LoadTensor("tiny_tex_shape", new TensorShape(1, grid.Count, Channels));
                var coords = TestUtils.LoadTensor("tiny_tex_coords", new TensorShape(grid.Count, 3));
                var t = new Tensor<float>(new TensorShape(1), new[] { 700f });
                owned.AddRange(new Tensor[] { x, shape, coords, t });
                float[] expected = TestUtils.LoadFromFile("tiny_tex_velocity");
                var v = SyncTask.Run(tower.StructuredLatentFlow.ExecuteAsync(x, coords, t, conditional, shape, sync: true));
                Assert.That(v.shape, Is.EqualTo(new TensorShape(1, grid.Count, Channels)));
                TestUtils.AssertClose(expected, v.DownloadToArray(), 1e-4f, "velocity");
                v = SyncTask.Run(tower.StructuredLatentFlow.ExecuteAsync(x, coords, t, pair, shape, sync: true));
                Assert.That(v.shape, Is.EqualTo(new TensorShape(2, grid.Count, Channels)));
                TestUtils.AssertClose(expected, v.DownloadToArray().Take(expected.Length).ToArray(), 1e-4f, "velocity in the CFG pair");
            } finally {
                owned.ForEach(o => o.Dispose());
            }
        }

        [Test]
        public void Flow_WithoutTheShapeLatent_Throws() {
            var owned = new List<Tensor>();
            try {
                using var tower = Open();
                var grid = Voxels();
                var x = TestUtils.LoadTensor("tiny_tex_x", new TensorShape(1, grid.Count, Channels));
                var coords = TestUtils.LoadTensor("tiny_tex_coords", new TensorShape(grid.Count, 3));
                var t = new Tensor<float>(new TensorShape(1), new[] { 700f });
                owned.AddRange(new Tensor[] { x, coords, t });
                Assert.Throws<System.ArgumentException>(() =>
                    SyncTask.Run(tower.StructuredLatentFlow.ExecuteAsync(x, coords, t, x, sync: true)));
            } finally {
                owned.ForEach(o => o.Dispose());
            }
        }

        /// <summary>
        /// Six steps of blip3d's sample_tex with the single-image record: CFG 3 with rescale 0.7 in the first steps, then
        /// the conditional velocity alone.
        /// </summary>
        [Test]
        public void Sampler_MatchesBlip3D() {
            var owned = new List<Tensor>();
            try {
                using var tower = Open();
                var grid = Voxels();
                var noise = TestUtils.LoadTensor("tiny_tex_noise", new TensorShape(1, grid.Count, Channels));
                var shape = TestUtils.LoadTensor("tiny_tex_shape", new TensorShape(1, grid.Count, Channels));
                owned.Add(noise);
                owned.Add(shape);
                var steps = new List<float[]>();
                var result = SyncTask.Run(tower.SampleTextureAsync(Record("image", owned), grid, shape, noise, Sampler,
                    (i, x) => steps.Add(x.DownloadToArray()), sync: true));
                owned.Add(result);
                Assert.That(steps.Count, Is.EqualTo(Sampler.Steps));
                for (int i = 0; i < steps.Count; i++) {
                    TestUtils.AssertClose(TestUtils.LoadFromFile($"tiny_tex_step_{i}"), steps[i], 1e-3f, $"latent after step {i}");
                }
            } finally {
                owned.ForEach(t => t.Dispose());
            }
        }
    }
}
