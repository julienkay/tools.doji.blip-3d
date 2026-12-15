using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The mesh of the voxels of a <see cref="ShapeDecoder"/>, as o_voxel's <c>flexible_dual_grid_to_mesh</c> makes it
    /// (eval mode, without hole filling).
    /// </summary>
    /// <remarks>
    /// Each voxel holds one vertex (the dual vertex) inside or near its cell. Each voxel edge that the surface crosses
    /// (an edge flag above 0) joins the dual vertices of the 4 voxels around that edge into a quad, if all 4 exist. The
    /// quad splits into two triangles along the diagonal whose voxels have the larger product of split weights. The
    /// mesh fits the box [-0.5, 0.5]³.
    /// </remarks>
    public static class FlexibleDualGrid {

        /// <summary>The 4 voxels around the edge of each axis, as offsets from the voxel.</summary>
        private static readonly int[,,] EdgeNeighbors = {
            { { 0, 0, 0 }, { 0, 0, 1 }, { 0, 1, 1 }, { 0, 1, 0 } },
            { { 0, 0, 0 }, { 1, 0, 0 }, { 1, 0, 1 }, { 0, 0, 1 } },
            { { 0, 0, 0 }, { 0, 1, 0 }, { 1, 1, 0 }, { 1, 0, 0 } },
        };

        /// <summary>
        /// The vertices (one per voxel, in the order of the voxels) and triangles of the mesh of
        /// <paramref name="voxels"/>.
        /// </summary>
        public static (Vector3[] vertices, int[] triangles) Extract(ShapeVoxels voxels) {
            int count = voxels.Count, channels = voxels.Channels;
            int[] coords = voxels.Coords;
            float[] f = voxels.Features;
            int resolution = voxels.Resolution;
            float margin = voxels.VoxelMargin, size = 1f / resolution;

            var vertices = new Vector3[count];
            var split = new float[count];
            var index = new Dictionary<long, int>(count);
            for (int n = 0; n < count; n++) {
                int row = n * channels;
                float Dual(int axis) => (1 + 2 * margin) * Sigmoid(f[row + axis]) - margin;
                vertices[n] = new Vector3((coords[3 * n] + Dual(0)) * size - 0.5f, (coords[3 * n + 1] + Dual(1)) * size - 0.5f,
                    (coords[3 * n + 2] + Dual(2)) * size - 0.5f);
                split[n] = Softplus(f[row + 6]);
                index[Key(coords[3 * n], coords[3 * n + 1], coords[3 * n + 2], resolution)] = n;
            }

            var triangles = new List<int>();
            Span<int> quad = stackalloc int[4];
            for (int n = 0; n < count; n++) {
                for (int axis = 0; axis < 3; axis++) {
                    if (!(f[n * channels + 3 + axis] > 0)) {
                        continue;
                    }
                    bool complete = true;
                    for (int k = 0; k < 4 && complete; k++) {
                        int x = coords[3 * n] + EdgeNeighbors[axis, k, 0];
                        int y = coords[3 * n + 1] + EdgeNeighbors[axis, k, 1];
                        int z = coords[3 * n + 2] + EdgeNeighbors[axis, k, 2];
                        complete = x < resolution && y < resolution && z < resolution &&
                                   index.TryGetValue(Key(x, y, z, resolution), out quad[k]);
                    }
                    if (!complete) {
                        continue;
                    }
                    if (split[quad[0]] * split[quad[2]] > split[quad[1]] * split[quad[3]]) {
                        triangles.Add(quad[0]); triangles.Add(quad[1]); triangles.Add(quad[2]);
                        triangles.Add(quad[0]); triangles.Add(quad[2]); triangles.Add(quad[3]);
                    } else {
                        triangles.Add(quad[0]); triangles.Add(quad[1]); triangles.Add(quad[3]);
                        triangles.Add(quad[3]); triangles.Add(quad[1]); triangles.Add(quad[2]);
                    }
                }
            }
            return (vertices, triangles.ToArray());
        }

        /// <summary>
        /// A Unity mesh of <paramref name="voxels"/>, with only the vertices that a triangle uses.
        /// </summary>
        /// <param name="texture">If not null, the attributes of the voxels from the <see cref="TextureDecoder"/>, which
        /// followed <paramref name="voxels"/>. Each vertex gets those of its voxel: base color and alpha as the vertex
        /// color, metallic and roughness as the second UV channel (TEXCOORD1), all clamped to [0, 1].</param>
        public static Mesh ToMesh(ShapeVoxels voxels, TextureVoxels texture = null) {
            if (texture != null && texture.Count != voxels.Count) {
                throw new ArgumentException($"The texture voxels ({texture.Count}) are not those of the shape ({voxels.Count}).", nameof(texture));
            }
            var (vertices, triangles) = Extract(voxels);
            var remap = new int[vertices.Length];
            Array.Fill(remap, -1);
            var used = new List<Vector3>();
            var colors = texture != null ? new List<Color>() : null;
            var pbr = texture != null ? new List<Vector2>() : null;
            for (int i = 0; i < triangles.Length; i++) {
                int v = triangles[i];
                if (remap[v] < 0) {
                    remap[v] = used.Count;
                    used.Add(vertices[v]);
                    if (texture != null) {
                        int row = v * texture.Channels;
                        float[] f = texture.Features;
                        colors.Add(new Color(Mathf.Clamp01(f[row]), Mathf.Clamp01(f[row + 1]), Mathf.Clamp01(f[row + 2]),
                            Mathf.Clamp01(f[row + 5])));
                        pbr.Add(new Vector2(Mathf.Clamp01(f[row + 3]), Mathf.Clamp01(f[row + 4])));
                    }
                }
                triangles[i] = remap[v];
            }
            var mesh = new Mesh { indexFormat = used.Count > 65535 ? IndexFormat.UInt32 : IndexFormat.UInt16 };
            mesh.SetVertices(used);
            if (texture != null) {
                mesh.SetColors(colors);
                mesh.SetUVs(1, pbr);
            }
            mesh.SetTriangles(triangles, 0);
            mesh.RecalculateNormals();
            mesh.RecalculateBounds();
            return mesh;
        }

        private static long Key(int x, int y, int z, int resolution) => ((long)x * resolution + y) * resolution + z;

        private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

        /// <summary>torch's softplus: log(1 + e^x), and x above 20.</summary>
        private static float Softplus(float x) => x > 20f ? x : MathF.Log(1f + MathF.Exp(x));
    }
}
