using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;
using UnityEngine.TestTools;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The mesh in Unity's axes and its GLB file: the mesh of the tiny decoders (make_tiny_shape_dec.py) faces out, and
    /// the GLB holds its vertices, vertex colors and material, and splits opaque and transparent faces as blip3d does.
    /// </summary>
    public class GlbExportTest {

        private const int LatentResolution = 8, Channels = 8;

        private static VoxelGrid Voxels() {
            int[] coords = TestUtils.LoadInts("tiny_shape_dec_coords");
            var occupied = new bool[LatentResolution * LatentResolution * LatentResolution];
            for (int n = 0; n < coords.Length / 3; n++) {
                occupied[(coords[3 * n] * LatentResolution + coords[3 * n + 1]) * LatentResolution + coords[3 * n + 2]] = true;
            }
            return new VoxelGrid(LatentResolution, occupied);
        }

        private static (ShapeVoxels, TextureVoxels) Decode() {
            var voxels = Voxels();
            ShapeVoxels shape;
            using (var decoder = ShapeDecoder.FromSingleFile(TinyModels.SparseStructure, "tiny_trellis2_shape_dec_f16.gguf", BackendType.CPU))
            using (var latent = TestUtils.LoadTensor("tiny_shape_dec_latent", new TensorShape(1, voxels.Count, Channels))) {
                shape = decoder.DecodeAsync(latent, voxels, sync: true).Result;
            }
            using (var decoder = TextureDecoder.FromSingleFile(TinyModels.SparseStructure, "tiny_trellis2_tex_dec_f16.gguf", BackendType.CPU))
            using (var latent = TestUtils.LoadTensor("tiny_tex_dec_latent", new TensorShape(1, voxels.Count, Channels))) {
                return (shape, decoder.DecodeAsync(latent, voxels, shape, sync: true).Result);
            }
        }

        /// <summary>
        /// A cube of 12 triangles with random windings: after <see cref="FlexibleDualGrid.Orient"/>, each faces out in
        /// TRELLIS's right-handed axes (cross(b - a, c - a) points away from the center).
        /// </summary>
        [Test]
        public void Orient_TurnsEveryFaceOut([Values(0, 1, 2, 3)] int seed) {
            var vertices = new Vector3[8];
            for (int i = 0; i < 8; i++) {
                vertices[i] = new Vector3(i & 1, i >> 1 & 1, i >> 2 & 1) - new Vector3(0.5f, 0.5f, 0.5f);
            }
            int[] quads = { 0, 1, 3, 2, 4, 5, 7, 6, 0, 1, 5, 4, 2, 3, 7, 6, 0, 2, 6, 4, 1, 3, 7, 5 };
            var random = new System.Random(seed);
            var triangles = new List<int>();
            for (int q = 0; q < 24; q += 4) {
                foreach (var t in new[] { new[] { 0, 1, 2 }, new[] { 0, 2, 3 } }) {
                    var corners = t.Select(k => quads[q + k]).ToArray();
                    if (random.Next(2) == 0) {
                        (corners[1], corners[2]) = (corners[2], corners[1]);
                    }
                    triangles.AddRange(corners);
                }
            }
            int[] array = triangles.ToArray();
            FlexibleDualGrid.Orient(vertices, array);
            for (int i = 0; i < array.Length; i += 3) {
                Vector3 a = vertices[array[i]], b = vertices[array[i + 1]], c = vertices[array[i + 2]];
                Assert.That(Vector3.Dot(Vector3.Cross(b - a, c - a), (a + b + c) / 3), Is.GreaterThan(0), $"triangle {i / 3}");
            }
        }

        /// <summary>
        /// In Unity's axes the front side of the tiny decoder's mesh (the side of cross(b - a, c - a), which Unity draws
        /// and RecalculateNormals points to) faces out: its signed volume is positive, and close to the volume that
        /// TRELLIS's axes give.
        /// </summary>
        [Test]
        public void Mesh_FacesOutInUnity() {
            var voxels = new ShapeVoxels(64, 0.5f, TestUtils.LoadInts("tiny_shape_dec_out_coords"),
                TestUtils.LoadFromFile("tiny_shape_dec_out"), 7);
            var mesh = FlexibleDualGrid.ToMesh(voxels);
            var v = mesh.vertices;
            int[] t = mesh.triangles;
            double volume = 0, size = 0;
            for (int i = 0; i < t.Length; i += 3) {
                double part = Vector3.Dot(v[t[i]], Vector3.Cross(v[t[i + 1]], v[t[i + 2]])) / 6;
                volume += part;
                size += System.Math.Abs(part);
            }
            Debug.Log($"Signed volume {volume:G4}, against {size:G4} for the absolute parts");
            Assert.That(volume, Is.GreaterThan(0.5 * size));
            Object.DestroyImmediate(mesh);
        }

        /// <summary>
        /// The mesh of the tiny decoder: two triangles that share an edge take it in opposite directions, unless a
        /// third triangle shares it too.
        /// </summary>
        [Test]
        public void Mesh_HasOneWinding() {
            var voxels = new ShapeVoxels(64, 0.5f, TestUtils.LoadInts("tiny_shape_dec_out_coords"),
                TestUtils.LoadFromFile("tiny_shape_dec_out"), 7);
            var mesh = FlexibleDualGrid.ToMesh(voxels);
            int[] t = mesh.triangles;
            var uses = new Dictionary<(int, int), int>();
            for (int i = 0; i < t.Length; i += 3) {
                for (int k = 0; k < 3; k++) {
                    var edge = (t[i + k], t[i + (k + 1) % 3]);
                    uses[edge] = uses.TryGetValue(edge, out int n) ? n + 1 : 1;
                }
            }
            int shared = 0, opposite = 0;
            foreach (var (edge, n) in uses) {
                int back = uses.TryGetValue((edge.Item2, edge.Item1), out int m) ? m : 0;
                if (n + back == 2 && edge.Item1 < edge.Item2) {
                    shared++;
                    if (n == 1) {
                        opposite++;
                    }
                }
            }
            Debug.Log($"{opposite} of {shared} edges of two triangles taken in opposite directions");
            Assert.That(shared, Is.GreaterThan(0));
            Assert.That(opposite, Is.EqualTo(shared));
            Object.DestroyImmediate(mesh);
        }

        [UnityTest]
        public IEnumerator Glb_HoldsTheMeshColorsAndMaterial() {
            var (shape, texture) = Decode();
            var mesh = FlexibleDualGrid.ToMesh(shape, texture);
            int vertices = mesh.vertexCount, indices = mesh.triangles.Length;
            var pbr = new List<Vector2>();
            mesh.GetUVs(1, pbr);
            float metallic = pbr.Average(p => p.x), roughness = pbr.Average(p => p.y);
            string path = Path.Combine(Path.GetTempPath(), "blip3d_tiny_test.glb");
            var task = GlbExport.SaveAsync(path, mesh);
            while (!task.IsCompleted) {
                yield return null;
            }
            Object.DestroyImmediate(mesh);
            Assert.That(task.Result, Is.True);

            var json = GlbJson(path);
            int total = 0;
            foreach (var primitive in json.meshes[0].primitives) {
                Assert.That(primitive.attributes.COLOR_0, Is.GreaterThanOrEqualTo(0), "vertex colors");
                Assert.That(primitive.attributes.NORMAL, Is.GreaterThanOrEqualTo(0), "normals");
                Assert.That(json.accessors[primitive.attributes.POSITION].count, Is.EqualTo(vertices));
                total += json.accessors[primitive.indices].count;
            }
            Assert.That(total, Is.EqualTo(indices));
            var factors = json.materials[0].pbrMetallicRoughness;
            Assert.That(factors.metallicFactor, Is.EqualTo(metallic).Within(1e-4f));
            Assert.That(factors.roughnessFactor, Is.EqualTo(roughness).Within(1e-4f));
            File.Delete(path);
        }

        /// <summary>
        /// The textured GLB of the tiny decoders has both textures, normals and UV coordinates, no vertex colors, and at
        /// most the target number of faces. The mesh faces out.
        /// </summary>
        [UnityTest]
        public IEnumerator TexturedGlb_HoldsTheTextures() {
            var (shape, texture) = Decode();
            var create = TexturedMesh.CreateAsync(shape, texture, targetFaces: 5000, textureSize: 256);
            while (!create.IsCompleted) {
                yield return null;
            }
            using var textured = create.Result;
            var v = textured.Mesh.vertices;
            int[] t = textured.Mesh.triangles;
            double volume = 0;
            for (int i = 0; i < t.Length; i += 3) {
                volume += Vector3.Dot(v[t[i]], Vector3.Cross(v[t[i + 1]], v[t[i + 2]])) / 6;
            }
            Assert.That(volume, Is.GreaterThan(0));
            Assert.That(t.Length, Is.LessThanOrEqualTo(3 * 5000));

            string path = Path.Combine(Path.GetTempPath(), "blip3d_tiny_textured_test.glb");
            var task = GlbExport.SaveAsync(path, textured);
            while (!task.IsCompleted) {
                yield return null;
            }
            Assert.That(task.Result, Is.True);
            var json = GlbJson(path);
            Assert.That(json.images.Select(i => i.mimeType), Is.EqualTo(new[] { "image/png", "image/png" }));
            Assert.That(json.meshes[0].primitives.Length, Is.EqualTo(textured.Mesh.subMeshCount));
            foreach (var primitive in json.meshes[0].primitives) {
                Assert.That(primitive.attributes.TEXCOORD_0, Is.GreaterThanOrEqualTo(0), "UV coordinates");
                Assert.That(primitive.attributes.NORMAL, Is.GreaterThanOrEqualTo(0), "normals");
                Assert.That(primitive.attributes.COLOR_0, Is.EqualTo(-1), "vertex colors");
            }
            foreach (var material in json.materials) {
                var pbr = material.pbrMetallicRoughness;
                Assert.That(json.textures[pbr.baseColorTexture.index].source, Is.EqualTo(0));
                Assert.That(json.textures[pbr.metallicRoughnessTexture.index].source, Is.EqualTo(1));
            }
            File.Delete(path);
        }

        [Test]
        public void Prepare_SplitsTransparentFaces([Values(0, 10, 100, 200)] int transparent) {
            const int faces = 200;
            var mesh = new Mesh();
            var vertices = new List<Vector3>();
            var colors = new List<Color>();
            var triangles = new List<int>();
            for (int f = 0; f < faces; f++) {
                float alpha = f < transparent ? 0.1f : 1f;
                for (int k = 0; k < 3; k++) {
                    triangles.Add(vertices.Count);
                    vertices.Add(new Vector3(f, k, k == 2 ? 1 : 0));
                    colors.Add(new Color(1, 0, 0, alpha));
                }
            }
            mesh.SetVertices(vertices);
            mesh.SetColors(colors);
            mesh.SetTriangles(triangles, 0);
            mesh.RecalculateNormals();
            var export = GlbExport.Prepare(mesh, out var materials);
            // Fewer than 64 transparent faces: all opaque. All transparent: one blended, double-sided primitive.
            var expected = transparent == 0 || transparent == 10 ? new[] { "opaque" }
                : transparent == faces ? new[] { "transparent" } : new[] { "opaque", "transparent" };
            Assert.That(materials.Select(m => m.name), Is.EqualTo(expected));
            Assert.That(export.subMeshCount, Is.EqualTo(expected.Length));
            Assert.That(Enumerable.Range(0, export.subMeshCount).Sum(i => export.GetTriangles(i).Length), Is.EqualTo(3 * faces));
            if (expected.Last() == "transparent") {
                Assert.That(materials.Last().doubleSided, Is.True);
                Assert.That(materials.Last().GetAlphaMode(), Is.EqualTo(GLTFast.Schema.Material.AlphaMode.Blend));
            }
            Object.DestroyImmediate(mesh);
            Object.DestroyImmediate(export);
        }

        /// <summary>The JSON chunk of a GLB file.</summary>
        private static Gltf GlbJson(string path) {
            byte[] bytes = File.ReadAllBytes(path);
            Assert.That(System.BitConverter.ToUInt32(bytes, 0), Is.EqualTo(0x46546C67u), "glTF magic");
            int length = System.BitConverter.ToInt32(bytes, 12);
            Assert.That(System.BitConverter.ToUInt32(bytes, 16), Is.EqualTo(0x4E4F534Au), "JSON chunk");
            string text = Encoding.UTF8.GetString(bytes, 20, length);
            return JsonUtility.FromJson<Gltf>(text);
        }

        // The parts of the glTF JSON that the test reads, for JsonUtility.
#pragma warning disable CS0649
        [System.Serializable] private class Gltf { public Accessor[] accessors; public GltfMesh[] meshes; public GltfMaterial[] materials; public Image[] images; public GltfTexture[] textures; }
        [System.Serializable] private class Accessor { public int count; }
        [System.Serializable] private class GltfMesh { public Primitive[] primitives; }
        [System.Serializable] private class Primitive { public Attributes attributes; public int indices = -1; }
        [System.Serializable] private class Attributes { public int POSITION = -1, NORMAL = -1, COLOR_0 = -1, TEXCOORD_0 = -1; }
        [System.Serializable] private class GltfMaterial { public Pbr pbrMetallicRoughness; }
        [System.Serializable] private class Pbr { public float metallicFactor = 1, roughnessFactor = 1; public TextureRef baseColorTexture, metallicRoughnessTexture; }
        [System.Serializable] private class TextureRef { public int index = -1; }
        [System.Serializable] private class Image { public string mimeType; }
        [System.Serializable] private class GltfTexture { public int source = -1; }
#pragma warning restore CS0649
    }
}
