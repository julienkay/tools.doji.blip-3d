using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Text.RegularExpressions;
using NUnit.Framework;
using Unity.InferenceEngine;
using Unity.Mathematics;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The tokens of the text conditioning against blip3d: the ids of its chat text and the tokens it keeps, with the
    /// processor of Qwen3-VL-2B-Instruct. tools/make_qwen_tokens.py writes the reference.
    /// </summary>
    public class QwenEncoderTokensTest {

        internal static QwenEncoder Open(string file) {
            try {
                return QwenEncoder.FromSingleFile(QwenEncoder.DefaultModelId, file, BackendType.GPUCompute);
            } catch (Exception e) when (e is System.IO.FileNotFoundException or InvalidOperationException) {
                Assert.Ignore($"{QwenEncoder.DefaultModelId}/{file} is not downloaded: {e.Message}");
                return null;
            }
        }

        [Test]
        public void Tokenize_GivesTheIdsAndKeptTokensOfBlip3d() {
            using var encoder = Open(QwenEncoder.DefaultFile);
            var lines = UnityEngine.Resources.Load<UnityEngine.TextAsset>("qwen_text_tokens").text
                .Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Assert.That(lines.Length, Is.EqualTo(15));
            foreach (string line in lines) {
                string[] columns = line.Split('\t');
                int template = int.Parse(columns[0]);
                string caption = Regex.Unescape(columns[1]);
                int[] ids = columns[2].Split(' ').Select(int.Parse).ToArray();
                int[] kept = columns[3].Split(' ').Select(int.Parse).ToArray();
                var (actualIds, actualKept) = encoder.Tokenize(caption, template);
                Assert.That(actualIds, Is.EqualTo(ids), $"ids of template {template}, {columns[1]}");
                Assert.That(actualKept, Is.EqualTo(kept), $"kept tokens of template {template}, {columns[1]}");
            }
        }
    }

    /// <summary>
    /// The tokens of the image conditioning against blip3d, for one and several images.
    /// tools/tiny_pipelines/make_tiny_vision.py writes the reference.
    /// </summary>
    public class QwenImageTokensTest {

        [Test]
        public void ImagePrompt_GivesTheIdsAndKeptTokensOfBlip3d() {
            using var encoder = QwenEncoderTokensTest.Open(QwenEncoder.DefaultFile);
            var lines = UnityEngine.Resources.Load<UnityEngine.TextAsset>("qwen_image_tokens").text
                .Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Assert.That(lines.Length, Is.EqualTo(2));
            foreach (string line in lines) {
                int[][] columns = line.Split('\t').Select(c => c.Split(' ').Select(int.Parse).ToArray()).ToArray();
                var grids = Enumerable.Range(0, columns[0].Length / 2).Select(i => new int2(columns[0][2 * i], columns[0][2 * i + 1])).ToArray();
                var prompt = encoder.ImagePrompt(grids);
                Assert.That(prompt.Ids, Is.EqualTo(columns[1]));
                Assert.That(Enumerable.Range(0, prompt.Ids.Length).Where(i => encoder.Conditions(prompt.Ids[i])), Is.EqualTo(columns[2]));
                Assert.That(prompt.Views.Count(v => v >= 0), Is.EqualTo(grids.Sum(g => g.x * g.y)));
            }
        }
    }

    /// <summary>
    /// The real encoder (<see cref="QwenEncoder.DefaultModelId"/>): Q4_K_M against Q8_0, and a caption through the
    /// sparse structure stage to voxels. Ignored when a file is missing.
    /// </summary>
    public class RealQwenEncoderTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private const string Q8 = "Qwen3VL-2B-Instruct-Q8_0.gguf";
        private const string Caption = "a red chair";

        private static float[] Hidden(string file, out int tokens) {
            using var encoder = QwenEncoder.FromSingleFile(QwenEncoder.DefaultModelId, file, Backend);
            // The first run uploads the weights and compiles the shaders.
            encoder.EncodeTextAsync(Caption, sync: true).Result.Qwen.Dispose();
            var watch = Stopwatch.StartNew();
            var record = encoder.EncodeTextAsync(Caption, sync: true).Result;
            using var qwen = record.Qwen;
            using var values = qwen.ReadbackAndClone();
            Debug.Log($"{file}: {qwen.shape} in {watch.ElapsedMilliseconds} ms");
            tokens = qwen.shape[1];
            return values.DownloadToArray();
        }

        [Test]
        public void Q4KM_IsCloseToQ8_0() {
            float[] baseline = Hidden(Q8, out int tokens);
            Assert.That(tokens, Is.EqualTo(18));
            Assert.That(baseline.All(float.IsFinite));
            float[] small = Hidden(QwenEncoder.DefaultFile, out _);
            // The error relative to the norm of each token: the connector of each tower starts with a norm.
            const int channels = 2048;
            var errors = new List<double>();
            for (int t = 0; t < tokens; t++) {
                double diff = 0, norm = 0;
                for (int c = 0; c < channels; c++) {
                    double a = baseline[t * channels + c], b = small[t * channels + c];
                    diff += (a - b) * (a - b);
                    norm += a * a;
                }
                errors.Add(Math.Sqrt(diff / norm));
            }
            Debug.Log($"Q4_K_M against Q8_0: relative error per token {errors.Average():F4} on average, {errors.Max():F4} at most");
            Assert.That(errors.Max(), Is.LessThan(0.5));
        }

        /// <summary>The caption through the encoder, the sparse structure tower and its decoder, with the text preset.</summary>
        [TestCase(Q8, "blip3d_ss_q4_k.gguf")]
        [TestCase(QwenEncoder.DefaultFile, "blip3d_ss_q4_k.gguf")]
        public void Caption_GivesVoxels(string encoderFile, string towerFile) {
            const int resolution = 16, channels = 8;
            var owned = new List<Tensor>();
            try {
                ConditionRecord record;
                using (var encoder = QwenEncoder.FromSingleFile(QwenEncoder.DefaultModelId, encoderFile, Backend)) {
                    record = encoder.EncodeTextAsync(Caption, sync: true).Result;
                    owned.Add(record.Qwen);
                }
                Tensor<float> latent;
                using (var tower = RealSparseStructureTest.Open(towerFile)) {
                    var noise = new Tensor<float>(new TensorShape(1, channels, resolution, resolution, resolution),
                        RealSparseStructureTest.Gaussian(channels * resolution * resolution * resolution, 0));
                    owned.Add(noise);
                    var watch = Stopwatch.StartNew();
                    latent = SyncTask.Run(tower.SampleSparseStructureAsync(record, noise, StageParams.TextSparseStructure, sync: true));
                    owned.Add(latent);
                    Debug.Log($"{towerFile}: {StageParams.TextSparseStructure.Steps} steps in {watch.ElapsedMilliseconds} ms (with the upload)");
                }
                RealSparseStructureTest.Decode(latent, "text_" + Caption.Replace(' ', '_') + "_" + System.IO.Path.GetFileNameWithoutExtension(encoderFile));
            } finally {
                owned.ForEach(o => o.Dispose());
            }
        }
    }
}
