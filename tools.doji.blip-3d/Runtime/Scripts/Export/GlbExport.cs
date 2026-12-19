using System;
using System.Collections.Generic;
using System.IO;
using System.Threading.Tasks;
using GLTFast.Export;
using GLTFast.Logging;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using GltfMaterial = GLTFast.Schema.Material;

namespace Doji.AI.Blip3D {

    /// <summary>Writes the mesh of a generation to a binary glTF file (GLB) with glTFast.</summary>
    /// <remarks>
    /// <para>
    /// With texture voxels, the file holds a <see cref="TexturedMesh"/>: the simplified mesh with a base color texture
    /// and a metallic-roughness texture, as blip3d's <c>export_glb</c> writes it. Opaque faces are single-sided and
    /// transparent ones double-sided and blended. The textures are PNG images, where blip3d writes WebP.
    /// </para>
    /// <para>
    /// The overload for a <see cref="Mesh"/> writes the mesh of <see cref="FlexibleDualGrid.ToMesh"/> at full detail.
    /// Its base color and alpha are the vertex colors (<c>COLOR_0</c>). glTF has no per-vertex metallic and roughness,
    /// so the material holds their mean over the vertices.
    /// </para>
    /// <para>The axes are those of TRELLIS.2's GLB files (see <see cref="Axes"/>).</para>
    /// </remarks>
    public static class GlbExport {

        private const float TransparentAlpha = 200f / 255f;
        private const int MinTransparentFaces = 64;
        private const float MinTransparentFraction = 0.003f;

        /// <summary>
        /// Writes the mesh of <paramref name="shape"/> to <paramref name="path"/>: with textures made from
        /// <paramref name="texture"/>, or at full detail without colors if that is null.
        /// </summary>
        /// <returns>Whether glTFast wrote the file.</returns>
        public static async Task<bool> SaveAsync(string path, ShapeVoxels shape, TextureVoxels texture = null) {
            if (texture != null) {
                using var textured = await TexturedMesh.CreateAsync(shape, texture);
                return await SaveAsync(path, textured);
            }
            var mesh = FlexibleDualGrid.ToMesh(shape);
            try {
                return await SaveAsync(path, mesh);
            } finally {
                UnityEngine.Object.DestroyImmediate(mesh);
            }
        }

        /// <summary>Writes <paramref name="mesh"/> with its textures to <paramref name="path"/>.</summary>
        /// <returns>Whether glTFast wrote the file.</returns>
        public static async Task<bool> SaveAsync(string path, TexturedMesh mesh) {
            var color = EncodeAsync(mesh.BaseColor, GraphicsFormat.R8G8B8A8_SRGB);
            var surface = EncodeAsync(mesh.MetallicRoughness, GraphicsFormat.R8G8B8A8_UNorm);
            var images = new[] { new PngImage("baseColor.png", await color), new PngImage("metallicRoughness.png", await surface) };
            var materials = new List<GltfMaterial>();
            if (mesh.HasOpaqueFaces) {
                materials.Add(Material("opaque", GltfMaterial.AlphaMode.Opaque, false, 1, 1));
            }
            if (mesh.HasTransparentFaces) {
                materials.Add(Material("translucent", GltfMaterial.AlphaMode.Blend, true, 1, 1));
            }
            return await WriteAsync(path, mesh.Mesh, materials, images, VertexAttributeUsage.Normal | VertexAttributeUsage.TexCoord0);
        }

        /// <summary>
        /// Writes <paramref name="mesh"/>, a mesh of <see cref="FlexibleDualGrid.ToMesh"/>, to <paramref name="path"/>.
        /// Its vertex colors and its metallic and roughness in TEXCOORD1, if it has them, make the material.
        /// </summary>
        /// <returns>Whether glTFast wrote the file.</returns>
        public static async Task<bool> SaveAsync(string path, Mesh mesh) {
            var export = Prepare(mesh, out var materials);
            try {
                return await WriteAsync(path, export, materials, null, VertexAttributeUsage.Normal | VertexAttributeUsage.Color);
            } finally {
                UnityEngine.Object.DestroyImmediate(export);
            }
        }

        /// <summary>Writes a mesh with one material per submesh.</summary>
        /// <param name="path">The file to write.</param>
        /// <param name="mesh">The mesh.</param>
        /// <param name="materials">The material of each submesh.</param>
        /// <param name="images">The base color and metallic-roughness images of all materials, or null.</param>
        /// <param name="attributes">The vertex attributes to keep besides the position.</param>
        private static async Task<bool> WriteAsync(string path, Mesh mesh, List<GltfMaterial> materials, PngImage[] images,
            VertexAttributeUsage attributes) {
            var units = new List<Material>();
            try {
                var writer = new GltfWriter(new ExportSettings {
                    Format = GltfFormat.Binary,
                    FileConflictResolution = FileConflictResolution.Overwrite,
                    PreservedVertexAttributes = attributes,
                    Deterministic = true,
                }, logger: new ConsoleLogger());
                if (images != null) {
                    int sampler = writer.AddSampler(images[0].FilterMode, images[0].WrapModeU, images[0].WrapModeV);
                    int color = writer.AddTexture(writer.AddImage(images[0]), sampler);
                    int surface = writer.AddTexture(writer.AddImage(images[1]), sampler);
                    foreach (var material in materials) {
                        material.pbrMetallicRoughness.baseColorTexture = new GLTFast.Schema.TextureInfo { index = color };
                        material.pbrMetallicRoughness.metallicRoughnessTexture = new GLTFast.Schema.TextureInfo { index = surface };
                    }
                }
                var ids = new int[materials.Count];
                for (int i = 0; i < materials.Count; i++) {
                    // glTFast keys materials by their Unity object; the exporter below ignores its shader and values.
                    var unit = new Material(Shader.Find("Hidden/InternalErrorShader")) { name = materials[i].name };
                    units.Add(unit);
                    writer.AddMaterial(unit, out ids[i], new FixedMaterialExport(materials[i]));
                }
                uint node = writer.AddNode(name: "BLIP-3D");
                writer.AddMeshToNode((int)node, mesh, ids, null);
                writer.AddScene(new[] { node }, "BLIP-3D");
                return await writer.SaveToFileAndDispose(path);
            } finally {
                foreach (var unit in units) {
                    UnityEngine.Object.DestroyImmediate(unit);
                }
            }
        }

        /// <summary>Encodes the first mip level of a texture as PNG on a worker thread.</summary>
        private static Task<byte[]> EncodeAsync(Texture2D texture, GraphicsFormat format) {
            var pixels = texture.GetPixels32();
            uint width = (uint)texture.width, height = (uint)texture.height;
            return Task.Run(() => ImageConversion.EncodeArrayToPNG(pixels, format, width, height));
        }

        /// <summary>
        /// A copy of <paramref name="mesh"/> with the vertex colors and normals only, its faces in an opaque and a
        /// blended submesh, and the glTF material of each submesh.
        /// </summary>
        internal static Mesh Prepare(Mesh mesh, out List<GltfMaterial> materials) {
            var colors = mesh.colors;
            bool colored = colors.Length == mesh.vertexCount;
            var pbr = new List<Vector2>();
            mesh.GetUVs(1, pbr);
            float metallic = 0, roughness = 1;
            if (pbr.Count == mesh.vertexCount && pbr.Count > 0) {
                double m = 0, r = 0;
                foreach (var v in pbr) {
                    m += v.x;
                    r += v.y;
                }
                metallic = (float)(m / pbr.Count);
                roughness = (float)(r / pbr.Count);
            }

            int[] triangles = mesh.triangles;
            var opaque = new List<int>(triangles.Length);
            var transparent = new List<int>();
            for (int i = 0; i < triangles.Length; i += 3) {
                bool clear = colored &&
                    (colors[triangles[i]].a + colors[triangles[i + 1]].a + colors[triangles[i + 2]].a) / 3 < TransparentAlpha;
                var list = clear ? transparent : opaque;
                list.Add(triangles[i]);
                list.Add(triangles[i + 1]);
                list.Add(triangles[i + 2]);
            }
            int faces = triangles.Length / 3, clearFaces = transparent.Count / 3;
            if (clearFaces < Math.Max(MinTransparentFaces, (int)(MinTransparentFraction * faces))) {
                opaque.AddRange(transparent);
                transparent.Clear();
            }

            var export = new Mesh { name = mesh.name, indexFormat = mesh.vertexCount > 65535 ? IndexFormat.UInt32 : IndexFormat.UInt16 };
            export.SetVertices(mesh.vertices);
            export.SetNormals(mesh.normals);
            if (colored) {
                export.SetColors(colors);
            }
            materials = new List<GltfMaterial>();
            var submeshes = new List<List<int>>();
            if (opaque.Count > 0) {
                submeshes.Add(opaque);
                // Double-sided: the decoded mesh has holes, through which its inside shows.
                materials.Add(Material("opaque", GltfMaterial.AlphaMode.Opaque, true, metallic, roughness));
            }
            if (transparent.Count > 0) {
                submeshes.Add(transparent);
                materials.Add(Material("transparent", GltfMaterial.AlphaMode.Blend, true, metallic, roughness));
            }
            export.subMeshCount = submeshes.Count;
            for (int i = 0; i < submeshes.Count; i++) {
                export.SetTriangles(submeshes[i], i, calculateBounds: false);
            }
            export.RecalculateBounds();
            return export;
        }

        private static GltfMaterial Material(string name, GltfMaterial.AlphaMode mode, bool doubleSided, float metallic, float roughness) {
            var material = new GltfMaterial {
                name = name,
                doubleSided = doubleSided,
                pbrMetallicRoughness = new GLTFast.Schema.PbrMetallicRoughness {
                    metallicFactor = metallic,
                    roughnessFactor = roughness,
                },
            };
            material.SetAlphaMode(mode);
            return material;
        }

        /// <summary>An image that is already encoded.</summary>
        private sealed class PngImage : ImageExportBase {

            private readonly byte[] _data;

            public PngImage(string fileName, byte[] data) {
                FileName = fileName;
                _data = data;
            }

            public override string FileName { get; }

            public override string MimeType => "image/png";

            public override FilterMode FilterMode => FilterMode.Trilinear;

            public override TextureWrapMode WrapModeU => TextureWrapMode.Repeat;

            public override TextureWrapMode WrapModeV => TextureWrapMode.Repeat;

            public override bool Write(string filePath, bool overwrite) {
                if (!overwrite && File.Exists(filePath)) {
                    return false;
                }
                File.WriteAllBytes(filePath, _data);
                return true;
            }

            public override byte[] GetData() => _data;
        }

        /// <summary>A glTF material made in advance, whatever the Unity material.</summary>
        private sealed class FixedMaterialExport : IMaterialExport {

            private readonly GltfMaterial _material;

            public FixedMaterialExport(GltfMaterial material) {
                _material = material;
            }

            public bool ConvertMaterial(Material uMaterial, out GltfMaterial material, IGltfWritable gltf, ICodeLogger logger) {
                material = _material;
                return true;
            }
        }
    }
}
