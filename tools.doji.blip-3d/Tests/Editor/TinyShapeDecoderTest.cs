using System.Collections.Generic;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The shape decoder against the upstream code: a tiny random TRELLIS.2 <c>SparseUnetVaeDecoder</c> with 4 levels in
    /// a GGUF file, its subdivisions and output for a random latent on a blob of voxels, and o_voxel's
    /// <c>flexible_dual_grid_to_mesh</c> of that output. tools/tiny_pipelines/make_tiny_shape_dec.py writes the files and
    /// the data. The float32 file runs the float convolution; the float16 file, which holds the same values, the
    /// convolution that reads packed float16 weights.
    /// </summary>
    public class TinyShapeDecoderTest {

        private static readonly BackendType[] Backends = { BackendType.GPUCompute, BackendType.CPU };
        private const int LatentResolution = 8, Resolution = 64, Channels = 8;
        private const string File = "tiny_trellis2_shape_dec.gguf";
        private static readonly string[] Files = { File, "tiny_trellis2_shape_dec_f16.gguf" };

        private static ShapeDecoder Open(BackendType backend, string file = File) =>
            ShapeDecoder.FromSingleFile(TinyModels.SparseStructure, file, backend);

        /// <summary>The voxels of the reference, which are in the order of argwhere, as a <see cref="VoxelGrid"/> keeps them.</summary>
        private static VoxelGrid Voxels() {
            int[] coords = TestUtils.LoadInts("tiny_shape_dec_coords");
            var occupied = new bool[LatentResolution * LatentResolution * LatentResolution];
            for (int n = 0; n < coords.Length / 3; n++) {
                occupied[(coords[3 * n] * LatentResolution + coords[3 * n + 1]) * LatentResolution + coords[3 * n + 2]] = true;
            }
            var grid = new VoxelGrid(LatentResolution, occupied);
            Assert.That(grid.Count, Is.EqualTo(coords.Length / 3));
            return grid;
        }

        [Test]
        public void Config_ComesFromTheFile() {
            using var decoder = Open(BackendType.CPU);
            Assert.That(decoder.Resolution, Is.EqualTo(Resolution));
            Assert.That(decoder.LatentResolution, Is.EqualTo(LatentResolution));
            Assert.That(decoder.VoxelMargin, Is.EqualTo(0.5f));
        }

        [Test]
        public void Subdivide_GivesTheChildrenOfChannel2Spatial() {
            int[] coords = TestUtils.LoadInts("tiny_shape_dec_coords");
            float[] logits = TestUtils.LoadFromFile("tiny_shape_dec_subdiv_0");
            var (children, index) = ShapeDecoder.Subdivide(coords, logits);
            Assert.That(index.Length, Is.EqualTo(logits.Count(v => v > 0)));
            Assert.That(children.Length, Is.EqualTo(3 * index.Length));
            // A child sits in its parent's cell.
            for (int m = 0; m < index.Length; m++) {
                int parent = index[m] / 8;
                for (int a = 0; a < 3; a++) {
                    Assert.That(children[3 * m + a] / 2, Is.EqualTo(coords[3 * parent + a]));
                }
            }
        }

        [Test]
        public void Decode_MatchesTrellis2([ValueSource(nameof(Backends))] BackendType backend, [ValueSource(nameof(Files))] string file) {
            using var decoder = Open(backend, file);
            using var latent = TestUtils.LoadTensor("tiny_shape_dec_latent", new TensorShape(1, Voxels().Count, Channels));
            var counts = new List<int>();
            var output = decoder.DecodeAsync(latent, Voxels(), sync: true, subdivisions: counts).Result;
            var expectedCounts = Enumerable.Range(0, 3)
                .Select(i => TestUtils.LoadFromFile($"tiny_shape_dec_subdiv_{i}").Count(v => v > 0)).ToArray();
            Assert.That(counts, Is.EqualTo(expectedCounts));
            Assert.That(latent.shape, Is.EqualTo(new TensorShape(1, Voxels().Count, Channels)), "the latent keeps its shape");
            Assert.That(output.Resolution, Is.EqualTo(Resolution));
            Assert.That(output.Coords, Is.EqualTo(TestUtils.LoadInts("tiny_shape_dec_out_coords")));
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_shape_dec_out"), output.Features, 1e-3f, "decoder output");
            Debug.Log($"voxels {Voxels().Count} -> {string.Join(" -> ", counts)}");
        }

        /// <summary>The mesh of the reference output, so that the decoder's float error does not flip a flag.</summary>
        [Test]
        public void Mesh_MatchesFlexibleDualGridToMesh() {
            var voxels = new ShapeVoxels(Resolution, 0.5f, TestUtils.LoadInts("tiny_shape_dec_out_coords"),
                TestUtils.LoadFromFile("tiny_shape_dec_out"), 7);
            var (vertices, triangles) = FlexibleDualGrid.Extract(voxels);
            Assert.That(triangles, Is.EqualTo(TestUtils.LoadInts("tiny_shape_dec_mesh_faces")));
            float[] flat = vertices.SelectMany(v => new[] { v.x, v.y, v.z }).ToArray();
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_shape_dec_mesh_vertices"), flat, 1e-6f, "vertices");
            var mesh = FlexibleDualGrid.ToMesh(voxels);
            Assert.That(mesh.triangles.Length, Is.EqualTo(triangles.Length));
            Object.DestroyImmediate(mesh);
        }
    }
}
