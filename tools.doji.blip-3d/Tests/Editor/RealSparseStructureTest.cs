using System.Collections.Generic;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The converted sparse structure tower (tools/convert_tower.py) against the upstream modules filled with the
    /// values that the GGUF file holds (tools/reference_tower.py --save). Random conditioning records stand in for the
    /// encoders. Ignored when the file or its reference data are missing.
    /// </summary>
    public class RealSparseStructureTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private const int Resolution = 16, Channels = 8, QwenChannels = 2048, CondChannels = 1024;

        private static readonly string[] Files = { "blip3d_ss_q4_k" };

        private bool _integerDotProducts;

        [SetUp]
        public void SetUp() {
            // The reference uses float products: compare with the float kernels.
            _integerDotProducts = BlockQuant.IntegerDotProducts;
            BlockQuant.IntegerDotProducts = false;
        }

        [TearDown]
        public void TearDown() => BlockQuant.IntegerDotProducts = _integerDotProducts;

        private static string Reference(string tag, string key) =>
            CacheFiles.Path("real", $"{tag}_{key}.txt", $"tools/reference_tower.py .cache/gguf/{tag}.gguf --save");

        private static float[] Load(string tag, string key) => TestUtils.LoadFromPath(Reference(tag, key));

        private static ConditionRecord Record(string tag, string name, List<Tensor> owned) {
            bool[] keep = Load(tag, $"{name}_qwen_keep").Select(v => v != 0).ToArray();
            var qwen = new Tensor<float>(new TensorShape(1, keep.Length, QwenChannels), Load(tag, $"{name}_qwen"));
            owned.Add(qwen);
            if (name == "text") {
                return ConditionRecord.ForText(qwen);
            }
            int[] dinoViews = Load(tag, $"{name}_dino_views").Select(v => (int)v).ToArray();
            var dino = new Tensor<float>(new TensorShape(1, dinoViews.Length, CondChannels), Load(tag, $"{name}_dino"));
            owned.Add(dino);
            return ConditionRecord.ForImages(qwen, keep, Load(tag, $"{name}_qwen_rc"), null, dino, dinoViews);
        }

        /// <summary>
        /// The conditioning pair and one velocity at t = 0.7 with the conditional tokens, for a text and a
        /// single-image record.
        /// </summary>
        [Test]
        public void Tower_MatchesUpstream([ValueSource(nameof(Files))] string tag, [Values("text", "image")] string record) {
            string path = CacheFiles.Path("gguf", tag + ".gguf", $"tools/convert_tower.py ss");
            var owned = new List<Tensor>();
            try {
                using var tower = Tower.FromGguf(path, Backend);
                var (pair, conditional) = SyncTask.Run(tower.Conditioning.ExecuteAsync(Record(tag, record, owned), sync: true));
                owned.Add(pair);
                owned.Add(conditional);
                float[] cond = Load(tag, $"{record}_cond");
                float[] values = pair.DownloadToArray();
                TestUtils.AssertClose(cond, values.Take(cond.Length).ToArray(), 1e-4f, "conditional tokens");
                TestUtils.AssertClose(Load(tag, $"{record}_uncond"), values.Skip(cond.Length).ToArray(), 1e-4f, "unconditional tokens");

                var x = new Tensor<float>(new TensorShape(1, Channels, Resolution, Resolution, Resolution), Load(tag, "x"));
                var t = new Tensor<float>(new TensorShape(1), new[] { 700f });
                owned.Add(x);
                owned.Add(t);
                var v = SyncTask.Run(tower.SparseStructureFlow.ExecuteAsync(x, t, conditional, sync: true));
                float[] expected = Load(tag, $"{record}_velocity");
                TestUtils.AssertClose(expected, v.DownloadToArray(), 1e-3f, "velocity");

                // The integer kernels quantize the input of the products to int8: the velocity moves a little.
                BlockQuant.IntegerDotProducts = true;
                v = SyncTask.Run(tower.SparseStructureFlow.ExecuteAsync(x, t, conditional, sync: true));
                TestUtils.AssertClose(expected, v.DownloadToArray(), 5e-2f, "velocity with integer dot products");
            } finally {
                owned.ForEach(o => o.Dispose());
            }
        }
    }
}
