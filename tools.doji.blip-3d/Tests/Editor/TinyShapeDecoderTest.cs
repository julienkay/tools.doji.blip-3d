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
            var output = decoder.DecodeAsync(latent, Voxels(), sync: true).Result;
            var counts = output.Subdivisions.Counts;
            var expectedCounts = Enumerable.Range(0, 3)
                .Select(i => TestUtils.LoadFromFile($"tiny_shape_dec_subdiv_{i}").Count(v => v > 0)).ToArray();
            Assert.That(counts, Is.EqualTo(expectedCounts));
            Assert.That(latent.shape, Is.EqualTo(new TensorShape(1, Voxels().Count, Channels)), "the latent keeps its shape");
            Assert.That(output.Resolution, Is.EqualTo(Resolution));
            Assert.That(output.Coords, Is.EqualTo(TestUtils.LoadInts("tiny_shape_dec_out_coords")));
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_shape_dec_out"), output.Features, 1e-3f, "decoder output");
            Debug.Log($"voxels {Voxels().Count} -> {string.Join(" -> ", counts)}");
        }

        /// <summary>The fine voxels of the cascade, from the formula of blip3d's <c>upsample_shape_coords</c> on the voxels of
        /// the last level.</summary>
        [Test]
        public void Upsample_GivesTheVoxelsOfBlip3D([Values] bool tiled) {
            const int fine = 2 * LatentResolution;
            using var decoder = Open(BackendType.GPUCompute);
            if (tiled) {
                (decoder.Levels.LevelBudget, decoder.Levels.TileVoxels) = (0, 2000);
            }
            using var latent = TestUtils.LoadTensor("tiny_shape_dec_latent", new TensorShape(1, Voxels().Count, Channels));
            var grid = decoder.UpsampleAsync(latent, Voxels(), sync: true).Result;
            int[] last = TestUtils.LoadInts("tiny_shape_dec_out_coords");
            var expected = Enumerable.Range(0, last.Length / 3)
                .Select(n => Enumerable.Range(0, 3).Select(a => (int)((last[3 * n + a] + 0.5f) / Resolution * fine)).ToArray())
                .Select(c => (c[0], c[1], c[2])).Distinct().OrderBy(c => c).ToArray();
            Assert.That(grid.Resolution, Is.EqualTo(fine));
            Assert.That(grid.Cells.Select(c => (c.x, c.y, c.z)).ToArray(), Is.EqualTo(expected));
        }

        /// <summary>
        /// A latent on the 16³ grid, as the 64³ one of the 1024³ cascade: the output in tiles, from the second level and from a
        /// later one, against that of all voxels at once, for the shape and the texture decoder.
        /// </summary>
        [Test]
        public void Tiles_GiveTheOutputOfTheWhole([Values(0L, 600000L)] long levelBudget, [Values(1500, 20000)] int tileVoxels) {
            const int fine = 2 * LatentResolution;
            var random = new System.Random(3);
            var occupied = new bool[fine * fine * fine];
            for (int n = 0; n < occupied.Length; n++) {
                var c = new Vector3(n / (fine * fine), n / fine % fine, n % fine) - Vector3.one * (fine - 1) / 2f;
                occupied[n] = c.magnitude > 4.5f && c.magnitude < 6.5f && random.NextDouble() > 0.1;
            }
            var voxels = new VoxelGrid(fine, occupied);
            var values = Enumerable.Range(0, voxels.Count * Channels).Select(_ => 2 * (float)random.NextDouble() - 1).ToArray();
            using var latent = new Tensor<float>(new TensorShape(1, voxels.Count, Channels), values);
            using var shapeDecoder = Open(BackendType.GPUCompute, Files[1]);
            using var textureDecoder = TextureDecoder.FromSingleFile(TinyModels.SparseStructure, "tiny_trellis2_tex_dec_f16.gguf");
            (shapeDecoder.Levels.LevelBudget, textureDecoder.Levels.LevelBudget) = (long.MaxValue, long.MaxValue);
            var shape = shapeDecoder.DecodeAsync(latent, voxels, sync: true).Result;
            var texture = textureDecoder.DecodeAsync(latent, voxels, shape, sync: true).Result;
            Assert.That(shape.Resolution, Is.EqualTo(2 * Resolution));

            (shapeDecoder.Levels.LevelBudget, textureDecoder.Levels.LevelBudget) = (levelBudget, levelBudget);
            (shapeDecoder.Levels.TileVoxels, textureDecoder.Levels.TileVoxels) = (tileVoxels, tileVoxels);
            var tiledShape = shapeDecoder.DecodeAsync(latent, voxels, sync: true).Result;
            Assert.That(tiledShape.Subdivisions.Counts, Is.EqualTo(shape.Subdivisions.Counts));
            for (int l = 0; l < shape.Subdivisions.Index.Count; l++) {
                Assert.That(tiledShape.Subdivisions.Index[l].SequenceEqual(shape.Subdivisions.Index[l]), $"index of level {l + 1}");
                Assert.That(tiledShape.Subdivisions.Coords[l].SequenceEqual(shape.Subdivisions.Coords[l]), $"voxels of level {l + 1}");
            }
            TestUtils.AssertClose(shape.Features, tiledShape.Features, 1e-5f, "shape");
            var tiledTexture = textureDecoder.DecodeAsync(latent, voxels, tiledShape, sync: true).Result;
            Assert.That(tiledTexture.Coords.SequenceEqual(texture.Coords));
            TestUtils.AssertClose(texture.Features, tiledTexture.Features, 1e-5f, "texture");
            Debug.Log($"voxels {voxels.Count} -> {string.Join(" -> ", shape.Subdivisions.Counts)}");
        }

        /// <summary>Tiles hold each voxel once inside, and all voxels up to the margin around.</summary>
        [Test]
        public void Split_CoversEachVoxelOnce() {
            int[] coords = TestUtils.LoadInts("tiny_shape_dec_out_coords");
            const int size = 1000, margin = 3;
            var tiles = VoxelTile.Split(coords, size, margin);
            Assert.That(tiles.Count, Is.GreaterThan(coords.Length / 3 / size));
            Assert.That(tiles.SelectMany(t => t.Roots()).Where(r => r >= 0).OrderBy(r => r), Is.EqualTo(Enumerable.Range(0, coords.Length / 3)));
            // The last level of TRELLIS.2 has no blocks; the one before has 4, the one before that 8.
            var blocks = new[] { 4, 16, 8, 4, 0 };
            Assert.That(VoxelTile.Margin(blocks, 4, 5), Is.EqualTo(1));
            Assert.That(VoxelTile.Margin(blocks, 3, 5), Is.EqualTo(7));
            Assert.That(VoxelTile.Margin(blocks, 2, 5), Is.EqualTo(14));
            Assert.That(VoxelTile.Margin(blocks, 3, 4), Is.EqualTo(5));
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
