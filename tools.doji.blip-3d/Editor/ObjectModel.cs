using System.Collections.Generic;
using System.Threading.Tasks;
using Unity.Collections;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace Doji.AI.Blip3D.Editor {

    /// <summary>The meshes and textures of an object that <see cref="ObjectRenderer"/> draws.</summary>
    internal sealed class ObjectModel {

        public struct Part {
            public Mesh Mesh;
            public int Submesh;
            public Matrix4x4 Matrix;

            /// <summary>Base color with alpha, or null for an object that has no textures yet.</summary>
            public Texture Color;

            /// <summary>Roughness in green and metallic in blue.</summary>
            public Texture Surface;

            /// <summary>Scale and offset of the UV coordinates.</summary>
            public Vector4 UVTransform;
            public bool Transparent;

            /// <summary>Whether the mesh has no normals and no winding.</summary>
            public bool Flat;
        }

        // A mesh of more voxels takes too much VRAM beside the texture stage.
        private const int MaxVoxels = 4_000_000;

        private static readonly int s_color = Shader.PropertyToID("baseColorTexture");
        private static readonly int s_surface = Shader.PropertyToID("metallicRoughnessTexture");

        private readonly Mesh _owned;

        public IReadOnlyList<Part> Parts { get; }
        public Bounds Bounds { get; }

        private ObjectModel(List<Part> parts, Mesh owned = null) {
            Parts = parts;
            _owned = owned;
            bool first = true;
            var bounds = new Bounds();
            foreach (var part in parts) {
                var b = GeometryUtility.CalculateBounds(Corners(part.Mesh.GetSubMesh(part.Submesh).bounds), part.Matrix);
                if (first) {
                    bounds = b;
                    first = false;
                } else {
                    bounds.Encapsulate(b);
                }
            }
            Bounds = bounds;
        }

        private static Vector3[] Corners(Bounds bounds) {
            var corners = new Vector3[8];
            for (int i = 0; i < 8; i++) {
                corners[i] = bounds.center + Vector3.Scale(bounds.extents, new Vector3(i & 1, i >> 1 & 1, i >> 2) * 2 - Vector3.one);
            }
            return corners;
        }

        /// <summary>The object of an imported GLB file, or null if it has no mesh.</summary>
        public static ObjectModel FromAsset(GameObject asset) {
            var parts = new List<Part>();
            foreach (var renderer in asset.GetComponentsInChildren<MeshRenderer>(true)) {
                var mesh = renderer.TryGetComponent(out MeshFilter filter) ? filter.sharedMesh : null;
                var materials = renderer.sharedMaterials;
                for (int i = 0; mesh != null && i < Mathf.Min(mesh.subMeshCount, materials.Length); i++) {
                    var material = materials[i];
                    bool textured = material != null && material.HasTexture(s_color);
                    Vector2 scale = textured ? material.GetTextureScale(s_color) : Vector2.one;
                    Vector2 offset = textured ? material.GetTextureOffset(s_color) : Vector2.zero;
                    parts.Add(new Part {
                        Mesh = mesh, Submesh = i, Matrix = renderer.localToWorldMatrix,
                        Color = textured ? material.GetTexture(s_color) : null,
                        Surface = textured && material.HasTexture(s_surface) ? material.GetTexture(s_surface) : null,
                        UVTransform = new Vector4(scale.x, scale.y, offset.x, offset.y),
                        Transparent = material != null && material.renderQueue >= (int)RenderQueue.Transparent,
                    });
                }
            }
            return parts.Count > 0 ? new ObjectModel(parts) : null;
        }

        /// <summary>The voxels of the structure stage as cubes. Dispose the model with <see cref="Destroy"/>.</summary>
        public static ObjectModel FromVoxels(VoxelGrid voxels) {
            var mesh = voxels.ToMesh();
            mesh.hideFlags = HideFlags.HideAndDontSave;
            return new ObjectModel(new List<Part> { new() { Mesh = mesh, Matrix = Matrix4x4.identity } }, mesh);
        }

        /// <summary>
        /// The surface of the shape stage, without normals and textures, or null if it is too large to show. Dispose the model
        /// with <see cref="Destroy"/>.
        /// </summary>
        public static async Task<ObjectModel> FromShapeAsync(ShapeVoxels shape) {
            if (shape.Count > MaxVoxels) {
                return null;
            }
            using var surface = await FlexibleDualGrid.ExtractAsync(shape, Allocator.Persistent, JobWait.Frames(default));
            if (surface.Faces.Length == 0) {
                return null;
            }
            const MeshUpdateFlags fast = MeshUpdateFlags.DontValidateIndices | MeshUpdateFlags.DontRecalculateBounds;
            int corners = 3 * surface.Faces.Length;
            var mesh = new Mesh { hideFlags = HideFlags.HideAndDontSave };
            mesh.SetVertexBufferParams(surface.Vertices.Length, new VertexAttributeDescriptor(VertexAttribute.Position));
            mesh.SetVertexBufferData(surface.Vertices.AsArray(), 0, 0, surface.Vertices.Length, 0, fast);
            mesh.SetIndexBufferParams(corners, IndexFormat.UInt32);
            mesh.SetIndexBufferData(surface.Faces.AsArray().Reinterpret<int>(UnsafeSize), 0, 0, corners, fast);
            mesh.SetSubMesh(0, new SubMeshDescriptor(0, corners) { bounds = new Bounds(Vector3.zero, Vector3.one) }, fast);
            mesh.RecalculateBounds();
            mesh.UploadMeshData(true);
            // The columns are where the axes of TRELLIS go in Unity (see Axes).
            var matrix = new Matrix4x4(Axes.FromTrellis(Vector3.right), Axes.FromTrellis(Vector3.up),
                Axes.FromTrellis(Vector3.forward), new Vector4(0, 0, 0, 1));
            return new ObjectModel(new List<Part> { new() { Mesh = mesh, Matrix = matrix, Flat = true } }, mesh);
        }

        /// <summary>The bytes of one face.</summary>
        private const int UnsafeSize = 3 * sizeof(int);

        /// <summary>Destroys the mesh of a preview. The meshes of an asset stay.</summary>
        public void Destroy() {
            if (_owned != null) {
                Object.DestroyImmediate(_owned);
            }
        }
    }
}
