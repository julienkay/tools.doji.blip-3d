using System.Collections.Generic;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The sparse structure tower against the upstream code: a tiny random tower in GGUF files (F32 and Q8_0), and
    /// reference data from blip3d's <c>cond_uncond</c>, TRELLIS.2's <c>SparseStructureFlowModel</c> and its
    /// <c>FlowEulerGuidanceIntervalSampler</c>. tools/tiny_pipelines/make_tiny_ss.py writes the files and the data.
    /// The references of the Q8_0 file come from the same code with the values the file holds.
    /// </summary>
    public class TinySparseStructureTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private const int Resolution = 4, Channels = 8, QwenChannels = 48, CondChannels = 64;
        private static readonly StageParams Sampler = new(6, 7.5f, 0.7f, (0.6f, 1f), 5f);

        private static readonly object[] Files = {
            new object[] { "tiny_blip3d_ss.gguf", "tiny_ss" },
            new object[] { "tiny_blip3d_ss_q8_0.gguf", "tiny_ss_q8_0" },
        };

        private bool _integerDotProducts;

        /// <summary>
        /// The references use float products. The integer kernels (Direct3D 12 and Vulkan) quantize the input of the
        /// matmuls to int8, which moves the output past the tolerance, so these tests use the float kernels.
        /// </summary>
        [SetUp]
        public void SetUp() {
            _integerDotProducts = BlockQuant.IntegerDotProducts;
            BlockQuant.IntegerDotProducts = false;
        }

        [TearDown]
        public void TearDown() => BlockQuant.IntegerDotProducts = _integerDotProducts;

        private static Tower Open(string file) => Tower.FromSingleFile(TinyModels.SparseStructure, file, Backend);

        [Test]
        public void Config_ComesFromTheFile() {
            using var tower = Open("tiny_blip3d_ss.gguf");
            var c = tower.Config;
            Assert.That(c.Kind, Is.EqualTo(TowerKind.SparseStructure));
            Assert.That(c.Resolution, Is.EqualTo(Resolution));
            Assert.That((c.InChannels, c.ModelChannels, c.Heads, c.HeadDim, c.MlpChannels, c.Blocks), Is.EqualTo((Channels, 96, 3, 32, 512, 2)));
            Assert.That((c.ConnectorInChannels, c.ConnectorChannels, c.ConnectorHeads, c.ConnectorBlocks, c.PatchLattice, c.Views),
                Is.EqualTo((QwenChannels, CondChannels, 2, 2, 4, 16)));
        }

        /// <summary>A record of the reference data: "text", "image" or "multiview".</summary>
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
            int[] qwenViews = name == "multiview" ? TestUtils.LoadInts(p + "qwen_views") : null;
            return ConditionRecord.ForImages(qwen, keep, TestUtils.LoadFromFile(p + "qwen_rc"), qwenViews, dino, dinoViews);
        }

        [Test]
        public void Conditioning_MatchesBlip3D([ValueSource(nameof(Files))] object[] file,
            [Values("text", "image", "multiview")] string record) {
            var owned = new List<Tensor>();
            try {
                using var tower = Open((string)file[0]);
                var (pair, conditional) = SyncTask.Run(tower.Conditioning.ExecuteAsync(Record(record, owned), sync: true));
                owned.Add(pair);
                owned.Add(conditional);
                float[] cond = TestUtils.LoadFromFile($"{file[1]}_{record}_cond");
                float[] uncond = TestUtils.LoadFromFile($"{file[1]}_{record}_uncond");
                Assert.That(pair.shape, Is.EqualTo(new TensorShape(2, cond.Length / CondChannels, CondChannels)));
                float[] values = pair.DownloadToArray();
                TestUtils.AssertClose(cond, values.Take(cond.Length).ToArray(), 1e-4f, "conditional tokens");
                TestUtils.AssertClose(uncond, values.Skip(cond.Length).ToArray(), 1e-4f, "unconditional tokens");
                TestUtils.AssertClose(cond, conditional.DownloadToArray(), 1e-4f, "conditional tokens alone");
            } finally {
                owned.ForEach(t => t.Dispose());
            }
        }

        /// <summary>
        /// One velocity with the conditional tokens of the text record, alone and as the first half of the CFG pair.
        /// </summary>
        [TestCaseSource(nameof(Files))]
        public void Flow_MatchesTrellis2(string file, string tag) {
            var owned = new List<Tensor>();
            try {
                using var tower = Open(file);
                var (pair, conditional) = SyncTask.Run(tower.Conditioning.ExecuteAsync(Record("text", owned), sync: true));
                owned.Add(pair);
                owned.Add(conditional);
                var x = TestUtils.LoadTensor($"{tag}_x", new TensorShape(1, Channels, Resolution, Resolution, Resolution));
                var t = new Tensor<float>(new TensorShape(1), new[] { 700f });
                owned.Add(x);
                owned.Add(t);
                float[] expected = TestUtils.LoadFromFile($"{tag}_velocity");
                var v = SyncTask.Run(tower.SparseStructureFlow.ExecuteAsync(x, t, conditional, sync: true));
                TestUtils.AssertClose(expected, v.DownloadToArray(), 1e-4f, "velocity");
                v = SyncTask.Run(tower.SparseStructureFlow.ExecuteAsync(x, t, pair, sync: true));
                Assert.That(v.shape[0], Is.EqualTo(2));
                TestUtils.AssertClose(expected, v.DownloadToArray().Take(expected.Length).ToArray(), 1e-4f, "velocity in the CFG pair");
            } finally {
                owned.ForEach(t => t.Dispose());
            }
        }

        /// <summary>
        /// Six steps of the released TRELLIS.2 sampler with the single-image record: CFG 7.5 with rescale 0.7 in the
        /// first steps, then the conditional velocity alone.
        /// </summary>
        [TestCaseSource(nameof(Files))]
        public void Sampler_MatchesTrellis2(string file, string tag) {
            var owned = new List<Tensor>();
            try {
                using var tower = Open(file);
                var noise = TestUtils.LoadTensor($"{tag}_noise", new TensorShape(1, Channels, Resolution, Resolution, Resolution));
                owned.Add(noise);
                Assert.That(Enumerable.Range(0, Sampler.Steps).Count(i => Sampler.Guided(Sampler.Times()[i])), Is.InRange(1, Sampler.Steps - 1),
                    "the test must cover guided and unguided steps");
                var steps = new List<float[]>();
                var result = SyncTask.Run(tower.SampleSparseStructureAsync(Record("image", owned), noise, Sampler,
                    (i, x) => steps.Add(x.DownloadToArray()), sync: true));
                owned.Add(result);
                Assert.That(steps.Count, Is.EqualTo(Sampler.Steps));
                for (int i = 0; i < steps.Count; i++) {
                    TestUtils.AssertClose(TestUtils.LoadFromFile($"{tag}_step_{i}"), steps[i], 1e-3f, $"latent after step {i}");
                }
            } finally {
                owned.ForEach(t => t.Dispose());
            }
        }
    }
}
