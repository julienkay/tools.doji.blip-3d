using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The texture decoder against the upstream code: a tiny random TRELLIS.2 <c>SparseUnetVaeDecoder</c> without
    /// <c>to_subdiv</c> in a float16 GGUF file, on the voxels of the tiny shape decoder with its subdivisions, as
    /// blip3d's <c>decode</c> runs it. tools/tiny_pipelines/make_tiny_shape_dec.py writes the files and the data.
    /// </summary>
    public class TinyTextureDecoderTest {

        private static readonly BackendType[] Backends = { BackendType.GPUCompute, BackendType.CPU };
        private const int LatentResolution = 8, Resolution = 64, Channels = 8;
        private const string ShapeFile = "tiny_trellis2_shape_dec_f16.gguf", File = "tiny_trellis2_tex_dec_f16.gguf";

        private static VoxelGrid Voxels() {
            int[] coords = TestUtils.LoadInts("tiny_shape_dec_coords");
            var occupied = new bool[LatentResolution * LatentResolution * LatentResolution];
            for (int n = 0; n < coords.Length / 3; n++) {
                occupied[(coords[3 * n] * LatentResolution + coords[3 * n + 1]) * LatentResolution + coords[3 * n + 2]] = true;
            }
            return new VoxelGrid(LatentResolution, occupied);
        }

        /// <summary>The shape decoder's output for its reference latent, with its subdivisions.</summary>
        private static ShapeVoxels Shape(BackendType backend, VoxelGrid voxels) {
            using var decoder = ShapeDecoder.FromSingleFile(TinyModels.SparseStructure, ShapeFile, backend);
            using var latent = TestUtils.LoadTensor("tiny_shape_dec_latent", new TensorShape(1, voxels.Count, Channels));
            return decoder.DecodeAsync(latent, voxels, sync: true).Result;
        }

        [Test]
        public void Config_ComesFromTheFile() {
            using var decoder = TextureDecoder.FromSingleFile(TinyModels.SparseStructure, File, BackendType.CPU);
            Assert.That(decoder.Resolution, Is.EqualTo(Resolution));
            Assert.That(decoder.LatentResolution, Is.EqualTo(LatentResolution));
        }

        [Test]
        public void Decode_MatchesTrellis2([ValueSource(nameof(Backends))] BackendType backend) {
            var voxels = Voxels();
            var shape = Shape(backend, voxels);
            using var decoder = TextureDecoder.FromSingleFile(TinyModels.SparseStructure, File, backend);
            using var latent = TestUtils.LoadTensor("tiny_tex_dec_latent", new TensorShape(1, voxels.Count, Channels));
            var output = decoder.DecodeAsync(latent, voxels, shape, sync: true).Result;
            Assert.That(output.Channels, Is.EqualTo(6));
            Assert.That(output.Coords, Is.EqualTo(TestUtils.LoadInts("tiny_tex_dec_out_coords")));
            Assert.That(output.Coords, Is.EqualTo(shape.Coords), "the voxels of the shape decoder, in its order");
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_tex_dec_out"), output.Features, 1e-3f, "decoder output");

            var mesh = FlexibleDualGrid.ToMesh(shape, output);
            Assert.That(mesh.colors.Length, Is.EqualTo(mesh.vertexCount));
            var pbr = new System.Collections.Generic.List<Vector2>();
            mesh.GetUVs(1, pbr);
            Assert.That(pbr.Count, Is.EqualTo(mesh.vertexCount));
            Assert.That(mesh.colors.All(c => c.r >= 0 && c.r <= 1 && c.a >= 0 && c.a <= 1));
            Object.DestroyImmediate(mesh);
        }

        [Test]
        public void Decode_WithoutSubdivisions_Throws() {
            var voxels = Voxels();
            using var decoder = TextureDecoder.FromSingleFile(TinyModels.SparseStructure, File, BackendType.CPU);
            using var latent = TestUtils.LoadTensor("tiny_tex_dec_latent", new TensorShape(1, voxels.Count, Channels));
            var bare = new ShapeVoxels(Resolution, 0.5f, new int[0], new float[0], 7);
            Assert.Throws<System.ArgumentException>(() => decoder.DecodeAsync(latent, voxels, bare, sync: true).GetAwaiter().GetResult());
        }

        [Test]
        public void ShapeDecoder_RejectsTheTextureDecoderFile() {
            Assert.Throws<System.ArgumentException>(() => ShapeDecoder.FromSingleFile(TinyModels.SparseStructure, File, BackendType.CPU));
        }
    }
}
