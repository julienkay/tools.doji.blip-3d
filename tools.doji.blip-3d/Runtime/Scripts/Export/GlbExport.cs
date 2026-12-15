using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using GLTFast.Export;
using GLTFast.Logging;
using UnityEngine;
using UnityEngine.Rendering;
using GltfMaterial = GLTFast.Schema.Material;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Writes the mesh of a generation to a binary glTF file (GLB) with glTFast: the mesh of the
    /// <see cref="ShapeDecoder"/> with the PBR attributes of the <see cref="TextureDecoder"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The base color and alpha are the vertex colors (<c>COLOR_0</c>), which glTF multiplies with the material's base
    /// color. glTF has no per-vertex metallic and roughness, so the material holds their mean over the vertices.
    /// TRELLIS.2's <c>to_glb</c> instead bakes the attributes into textures on a UV atlas of a simplified mesh.
    /// </para>
    /// <para>
    /// Faces are opaque or blended as blip3d's export splits them: a face is transparent if the mean alpha of its
    /// corners is below 200 / 255. With few transparent faces (fewer than 64, or than 0.3 % of the faces) the whole
    /// mesh is opaque; with only transparent faces it is blended; otherwise the mesh has an opaque and a blended
    /// primitive. Both are double-sided, as TRELLIS.2's <c>to_glb</c> without remeshing, because the mesh has holes.
    /// The axes are those of TRELLIS.2's GLB files (see <see cref="Axes"/>).
    /// </para>
    /// </remarks>
    public static class GlbExport {

        private const float TransparentAlpha = 200f / 255f;
        private const int MinTransparentFaces = 64;
        private const float MinTransparentFraction = 0.003f;

        /// <summary>Writes the mesh of <paramref name="shape"/>, colored by <paramref name="texture"/> if not null, to
        /// <paramref name="path"/>.</summary>
        /// <returns>Whether glTFast wrote the file.</returns>
        public static async Task<bool> SaveAsync(string path, ShapeVoxels shape, TextureVoxels texture = null) {
            var mesh = FlexibleDualGrid.ToMesh(shape, texture);
            try {
                return await SaveAsync(path, mesh);
            } finally {
                UnityEngine.Object.DestroyImmediate(mesh);
            }
        }

        /// <summary>
        /// Writes <paramref name="mesh"/>, a mesh of <see cref="FlexibleDualGrid.ToMesh"/>, to <paramref name="path"/>.
        /// Its vertex colors and its metallic and roughness in TEXCOORD1, if it has them, make the material.
        /// </summary>
        /// <returns>Whether glTFast wrote the file.</returns>
        public static async Task<bool> SaveAsync(string path, Mesh mesh) {
            var export = Prepare(mesh, out var materials);
            var units = new List<Material>();
            try {
                var writer = new GltfWriter(new ExportSettings {
                    Format = GltfFormat.Binary,
                    FileConflictResolution = FileConflictResolution.Overwrite,
                    PreservedVertexAttributes = VertexAttributeUsage.Normal | VertexAttributeUsage.Color,
                    Deterministic = true,
                }, logger: new ConsoleLogger());
                var ids = new int[materials.Count];
                for (int i = 0; i < materials.Count; i++) {
                    // glTFast keys materials by their Unity object; the exporter below ignores its shader and values.
                    var unit = new Material(Shader.Find("Hidden/InternalErrorShader")) { name = materials[i].name };
                    units.Add(unit);
                    writer.AddMaterial(unit, out ids[i], new FixedMaterialExport(materials[i]));
                }
                uint node = writer.AddNode(name: "BLIP-3D");
                writer.AddMeshToNode((int)node, export, ids, null);
                writer.AddScene(new[] { node }, "BLIP-3D");
                return await writer.SaveToFileAndDispose(path);
            } finally {
                UnityEngine.Object.DestroyImmediate(export);
                foreach (var unit in units) {
                    UnityEngine.Object.DestroyImmediate(unit);
                }
            }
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
                // Double-sided: the mesh has holes (no hole filling yet), through which its inside shows.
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
