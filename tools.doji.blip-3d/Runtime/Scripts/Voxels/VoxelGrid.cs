using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The occupied cells of a cubic grid, as the sparse structure stage gives them to the later stages: blip3d's
    /// <c>coords</c> without the batch column.
    /// </summary>
    /// <remarks>
    /// A cell is (i, j, k), the indices of the axes 2, 3 and 4 of the decoder's output (1, 1, r, r, r), in the order of
    /// <c>torch.argwhere</c>. TRELLIS works with z up: i is x, j is y and k is z. <see cref="ToMesh"/> turns that into
    /// Unity's left-handed y up, with x = i, y = k and z = j.
    /// </remarks>
    public sealed class VoxelGrid {

        /// <summary>The number of cells along each axis.</summary>
        public int Resolution { get; }

        /// <summary>The occupied cells, in row-major order of (i, j, k).</summary>
        public IReadOnlyList<Vector3Int> Cells => _cells;

        public int Count => _cells.Count;

        private readonly List<Vector3Int> _cells;
        private readonly bool[] _occupied;

        public VoxelGrid(int resolution, bool[] occupied) {
            if (occupied.Length != resolution * resolution * resolution) {
                throw new ArgumentException($"A grid of {resolution}³ cells needs {resolution * resolution * resolution} values, not {occupied.Length}.");
            }
            Resolution = resolution;
            _occupied = occupied;
            _cells = new List<Vector3Int>();
            for (int n = 0; n < occupied.Length; n++) {
                if (occupied[n]) {
                    _cells.Add(new Vector3Int(n / (resolution * resolution), n / resolution % resolution, n % resolution));
                }
            }
        }

        /// <summary>The cells whose logit is above 0, from the logits of a grid in row-major order.</summary>
        public static VoxelGrid FromLogits(float[] logits, int resolution) {
            var occupied = new bool[logits.Length];
            for (int n = 0; n < logits.Length; n++) {
                occupied[n] = logits[n] > 0;
            }
            return new VoxelGrid(resolution, occupied);
        }

        /// <summary>Whether cell (i, j, k) is occupied; false outside the grid.</summary>
        public bool IsOccupied(int i, int j, int k) {
            int r = Resolution;
            return i >= 0 && j >= 0 && k >= 0 && i < r && j < r && k < r && _occupied[(i * r + j) * r + k];
        }

        // The six faces of a unit cube in grid axes (i, j, k): the normal, then the 4 corners counterclockwise seen
        // from outside.
        private static readonly (Vector3Int normal, Vector3Int[] corners)[] Faces = {
            (new(1, 0, 0), new Vector3Int[] { new(1, 0, 0), new(1, 1, 0), new(1, 1, 1), new(1, 0, 1) }),
            (new(-1, 0, 0), new Vector3Int[] { new(0, 0, 0), new(0, 0, 1), new(0, 1, 1), new(0, 1, 0) }),
            (new(0, 1, 0), new Vector3Int[] { new(0, 1, 0), new(0, 1, 1), new(1, 1, 1), new(1, 1, 0) }),
            (new(0, -1, 0), new Vector3Int[] { new(0, 0, 0), new(1, 0, 0), new(1, 0, 1), new(0, 0, 1) }),
            (new(0, 0, 1), new Vector3Int[] { new(0, 0, 1), new(1, 0, 1), new(1, 1, 1), new(0, 1, 1) }),
            (new(0, 0, -1), new Vector3Int[] { new(0, 0, 0), new(0, 1, 0), new(1, 1, 0), new(1, 0, 0) }),
        };

        /// <summary>
        /// A mesh of the faces between an occupied and an empty cell, in a cube of side <paramref name="size"/>
        /// around the origin, with flat normals.
        /// </summary>
        public Mesh ToMesh(float size = 1f) {
            var vertices = new List<Vector3>();
            var normals = new List<Vector3>();
            var indices = new List<int>();
            float scale = size / Resolution, half = size / 2;
            Vector3 ToUnity(Vector3 grid) => new Vector3(grid.x * scale - half, grid.z * scale - half, grid.y * scale - half);
            foreach (var cell in _cells) {
                foreach (var (normal, corners) in Faces) {
                    if (IsOccupied(cell.x + normal.x, cell.y + normal.y, cell.z + normal.z)) {
                        continue;
                    }
                    int start = vertices.Count;
                    var n = ToUnity(normal) + new Vector3(half, half, half);
                    foreach (var corner in corners) {
                        vertices.Add(ToUnity(cell + corner));
                        normals.Add(n.normalized);
                    }
                    // Swapping y and z mirrors the grid: in Unity space, cross(b - a, c - a) of the corners in their
                    // order points inward. Unity's front face has that cross product toward the viewer, so the
                    // triangles take the corners in reverse.
                    indices.Add(start);
                    indices.Add(start + 2);
                    indices.Add(start + 1);
                    indices.Add(start);
                    indices.Add(start + 3);
                    indices.Add(start + 2);
                }
            }
            var mesh = new Mesh { name = $"Voxels {Resolution}³", indexFormat = vertices.Count > 65535 ? IndexFormat.UInt32 : IndexFormat.UInt16 };
            mesh.SetVertices(vertices);
            mesh.SetNormals(normals);
            mesh.SetTriangles(indices, 0);
            mesh.RecalculateBounds();
            return mesh;
        }
    }
}
