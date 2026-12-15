using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The converted shape tower (tools/convert_tower.py shape) after the real text conditioning and sparse structure
    /// stage: a caption to the shape latent of its voxels. Ignored when a file is missing.
    /// </summary>
    public class RealShapeTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private const int Resolution = 16, Channels = 8, ShapeChannels = 32;
        private const string Caption = "a red chair";

        private static Tower OpenShape(string file) =>
            Tower.FromGguf(CacheFiles.Path("gguf", file, "tools/fetch_tower.py shape, then tools/convert_tower.py shape --type <type>"), Backend);

        [TestCase("blip3d_shape_q4_k.gguf")]
        public void Caption_GivesAShapeLatent(string file) {
            var owned = new List<Tensor>();
            try {
                using var shape = OpenShape(file);
                ConditionRecord record;
                using (var encoder = QwenEncoder.FromSingleFile(QwenEncoder.DefaultModelId, QwenEncoder.DefaultFile, Backend)) {
                    record = encoder.EncodeTextAsync(Caption, sync: true).Result;
                    owned.Add(record.Qwen);
                }
                Tensor<float> structure;
                using (var tower = RealSparseStructureTest.Open("blip3d_ss_q4_k.gguf")) {
                    var noise = new Tensor<float>(new TensorShape(1, Channels, Resolution, Resolution, Resolution),
                        RealSparseStructureTest.Gaussian(Channels * Resolution * Resolution * Resolution, 0));
                    owned.Add(noise);
                    structure = SyncTask.Run(tower.SampleSparseStructureAsync(record, noise, StageParams.TextSparseStructure, sync: true));
                    owned.Add(structure);
                }
                var voxels = RealSparseStructureTest.Decode(structure, "shape_" + Caption.Replace(' ', '_'));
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
            } finally {
                owned.ForEach(o => o.Dispose());
            }
        }
    }
}
