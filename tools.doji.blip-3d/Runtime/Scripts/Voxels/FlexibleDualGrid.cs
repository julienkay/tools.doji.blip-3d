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
    /// mesh fits the box [-0.5, 0.5]³. <see cref="Extract"/> gives TRELLIS's axes, <see cref="ToMesh"/> Unity's (see
    /// <see cref="Axes"/>).
    /// <para>
    /// The winding of a quad depends only on the axis of its edge, so the triangles of <see cref="Extract"/> face in or
    /// out at random. <see cref="ToMesh"/> orients them first (see <see cref="Orient"/>).
    /// </para>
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
        /// A Unity mesh of <paramref name="voxels"/>, with only the vertices that a triangle uses, y up.
        /// </summary>
        /// <param name="texture">If not null, the attributes of the voxels from the <see cref="TextureDecoder"/>, which
        /// followed <paramref name="voxels"/>. Each vertex gets those of its voxel: base color and alpha as the vertex
        /// color, metallic and roughness as the second UV channel (TEXCOORD1), all clamped to [0, 1].</param>
        public static Mesh ToMesh(ShapeVoxels voxels, TextureVoxels texture = null) {
            if (texture != null && texture.Count != voxels.Count) {
                throw new ArgumentException($"The texture voxels ({texture.Count}) are not those of the shape ({voxels.Count}).", nameof(texture));
            }
            var (vertices, triangles) = Extract(voxels);
            Orient(vertices, triangles);
            var remap = new int[vertices.Length];
            Array.Fill(remap, -1);
            var used = new List<Vector3>();
            var colors = texture != null ? new List<Color>() : null;
            var pbr = texture != null ? new List<Vector2>() : null;
            for (int i = 0; i < triangles.Length; i++) {
                int v = triangles[i];
                if (remap[v] < 0) {
                    remap[v] = used.Count;
                    used.Add(Axes.FromTrellis(vertices[v]));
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
            // The axes of Unity mirror TRELLIS's, which turns the outward side of each triangle inward. Unity's front
            // side is that of cross(b - a, c - a), so the triangles take their corners in reverse.
            for (int i = 0; i < triangles.Length; i += 3) {
                (triangles[i + 1], triangles[i + 2]) = (triangles[i + 2], triangles[i + 1]);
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

        /// <summary>
        /// Gives the triangles one winding: two triangles that share an edge take it in opposite directions, and each
        /// connected part faces out (its signed volume, in TRELLIS's right-handed axes, is positive). As trimesh's
        /// <c>fix_normals</c>. An edge of more than two triangles does not join them.
        /// </summary>
        /// <returns>The number of triangles that turned.</returns>
        internal static int Orient(Vector3[] vertices, int[] triangles) {
            int faces = triangles.Length / 3;
            if (faces == 0) {
                return 0;
            }
            // For each side of each face, the face across it (or -1), and whether both take the edge the same way.
            var across = new int[3 * faces];
            var same = new bool[3 * faces];
            Array.Fill(across, -1);
            var first = new Dictionary<long, int>(3 * faces);
            var shared = new HashSet<long>();
            long count = vertices.Length;
            for (int side = 0; side < 3 * faces; side++) {
                int f = side / 3, k = side % 3;
                int a = triangles[3 * f + k], b = triangles[3 * f + (k + 1) % 3];
                long key = Math.Min(a, b) * count + Math.Max(a, b);
                if (first.TryGetValue(key, out int other)) {
                    if (!shared.Add(key)) {
                        // A third face: the edge joins no faces. The second face's link to the first stays, but
                        // the walk below follows only links that go both ways.
                        across[other] = -1;
                        continue;
                    }
                    int g = other / 3, j = other % 3;
                    bool sameWay = triangles[3 * g + j] == a;
                    across[side] = other;
                    across[other] = side;
                    same[side] = same[other] = sameWay;
                } else {
                    first[key] = side;
                }
            }

            var flip = new bool[faces];
            var visited = new bool[faces];
            var part = new List<int>();
            var queue = new Queue<int>();
            int turned = 0;
            for (int start = 0; start < faces; start++) {
                if (visited[start]) {
                    continue;
                }
                part.Clear();
                visited[start] = true;
                queue.Enqueue(start);
                while (queue.Count > 0) {
                    int f = queue.Dequeue();
                    part.Add(f);
                    for (int k = 0; k < 3; k++) {
                        int other = across[3 * f + k];
                        if (other < 0 || across[other] != 3 * f + k) {
                            continue;
                        }
                        int g = other / 3;
                        if (!visited[g]) {
                            visited[g] = true;
                            // Taking the edge the same way, the two need opposite turns.
                            flip[g] = flip[f] ^ same[3 * f + k];
                            queue.Enqueue(g);
                        }
                    }
                }
                double volume = 0;
                foreach (int f in part) {
                    var a = vertices[triangles[3 * f]];
                    var b = vertices[triangles[3 * f + 1]];
                    var c = vertices[triangles[3 * f + 2]];
                    double v = Vector3.Dot(a, Vector3.Cross(b, c));
                    volume += flip[f] ? -v : v;
                }
                bool outward = volume >= 0;
                foreach (int f in part) {
                    if (flip[f] == outward) {
                        (triangles[3 * f + 1], triangles[3 * f + 2]) = (triangles[3 * f + 2], triangles[3 * f + 1]);
                        turned++;
                    }
                }
            }
            return turned;
        }

        private static long Key(int x, int y, int z, int resolution) => ((long)x * resolution + y) * resolution + z;

        private static float Sigmoid(float x) => 1f / (1f + MathF.Exp(-x));

        /// <summary>torch's softplus: log(1 + e^x), and x above 20.</summary>
        private static float Softplus(float x) => x > 20f ? x : MathF.Log(1f + MathF.Exp(x));
    }
}
