using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The sparse structure decoder against the upstream code: a tiny random TRELLIS <c>SparseStructureDecoder</c> in a
    /// GGUF file with float16 convolutions, its logits for a random latent, and the occupancy that blip3d's
    /// <c>occ_to_coords</c> takes from them. tools/tiny_pipelines/make_tiny_ss_dec.py writes the file and the data.
    /// </summary>
    public class TinySparseStructureDecoderTest {

        private const BackendType Backend = BackendType.GPUCompute;
        private const int Resolution = 4, Channels = 8;
        private const string File = "tiny_trellis_ss_dec.gguf";

        private static SparseStructureDecoder Open() =>
            SparseStructureDecoder.FromSingleFile(TinyModels.SparseStructure, File, Resolution, Backend);

        private static Tensor<float> Latent() =>
            TestUtils.LoadTensor("tiny_ss_dec_latent", new TensorShape(1, Channels, Resolution, Resolution, Resolution));

        [Test]
        public void Logits_MatchTrellis() {
            using var decoder = Open();
            using var latent = Latent();
            var (logits, pooled) = decoder.ExecuteAsync(latent, sync: true).Result;
            Assert.That(logits.shape, Is.EqualTo(new TensorShape(1, 1, 4 * Resolution, 4 * Resolution, 4 * Resolution)));
            Assert.That(pooled.shape, Is.EqualTo(new TensorShape(1, 1, 2 * Resolution, 2 * Resolution, 2 * Resolution)));
            using var l = logits.ReadbackAndClone();
            using var p = pooled.ReadbackAndClone();
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_ss_dec_logits"), l.DownloadToArray(), 1e-4f, "logits");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_ss_dec_pooled"), p.DownloadToArray(), 1e-4f, "pooled logits");
        }

        [Test]
        public void Decode_GivesTheCellsOfOccToCoords() {
            using var decoder = Open();
            using var latent = Latent();
            var grid = decoder.DecodeAsync(latent, sync: true).Result;
            Assert.That(grid.Resolution, Is.EqualTo(2 * Resolution));
            var expected = TestUtils.LoadBools("tiny_ss_dec_occupancy");
            float[] pooled = TestUtils.LoadFromFile("tiny_ss_dec_pooled");
            int r = grid.Resolution, checkedCells = 0;
            for (int n = 0; n < expected.Length; n++) {
                // A logit within float error of 0 may fall on either side.
                if (Mathf.Abs(pooled[n]) < 1e-3f) {
                    continue;
                }
                checkedCells++;
                Assert.That(grid.IsOccupied(n / (r * r), n / r % r, n % r), Is.EqualTo(expected[n]), $"cell {n}");
            }
            Assert.That(checkedCells, Is.GreaterThan(expected.Length * 9 / 10));
            Assert.That(grid.Count, Is.EqualTo(expected.Count(o => o)).Within(expected.Length - checkedCells));
            Debug.Log($"{grid.Count} of {expected.Length} cells occupied");
        }
    }

    public class VoxelGridTest {

        [Test]
        public void ToMesh_HasTheOuterFacesFacingOut() {
            // Two neighboring cells along k: 10 outer faces, the shared one hidden.
            var occupied = new bool[8];
            occupied[0] = occupied[1] = true;
            var grid = new VoxelGrid(2, occupied);
            Assert.That(grid.Cells, Is.EqualTo(new[] { new Vector3Int(0, 0, 0), new Vector3Int(0, 0, 1) }));
            var mesh = grid.ToMesh(2f);
            Assert.That(mesh.vertexCount, Is.EqualTo(40));
            Assert.That(mesh.triangles.Length, Is.EqualTo(60));
            var v = mesh.vertices;
            var normals = mesh.normals;
            int[] t = mesh.triangles;
            for (int i = 0; i < t.Length; i += 3) {
                var front = Vector3.Cross(v[t[i + 1]] - v[t[i]], v[t[i + 2]] - v[t[i]]);
                Assert.That(Vector3.Dot(front, normals[t[i]]), Is.GreaterThan(0), $"triangle {i / 3} faces in");
            }
            // k is Unity's y: the cells stack up, from -1 to 1 in a cube of side 2. i and j are -x and -z.
            Assert.That(mesh.bounds.min, Is.EqualTo(new Vector3(0, -1, 0)));
            Assert.That(mesh.bounds.max, Is.EqualTo(new Vector3(1, 1, 1)));
        }
    }
}
