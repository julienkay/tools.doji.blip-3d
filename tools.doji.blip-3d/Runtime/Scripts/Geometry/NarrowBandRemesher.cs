using System.Threading.Tasks;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Wraps a mesh in a closed shell with one winding, as CuMesh's <c>remesh_narrow_band_dc</c> with
    /// <c>project_back=0</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The shell is the surface at the distance <c>band</c> cells from the mesh, on both sides of it. It closes gaps
    /// narrower than that and faces away from the mesh everywhere.
    /// </para>
    /// <para>
    /// A grid of at most 32³ cells is refined to the full resolution. Each step keeps the cells whose center is within
    /// 0.87 cells of the shell. Dual contouring then places one vertex per cell at the mean of the crossings of its
    /// edges, and joins the 4 cells around each crossed edge to two triangles.
    /// </para>
    /// </remarks>
    internal static class NarrowBandRemesher {

        /// <summary>Half the diagonal of a cell, as upstream rounds it.</summary>
        private const float HalfDiagonal = 0.87f;

        /// <param name="bvh">The mesh to wrap.</param>
        /// <param name="resolution">The number of cells along each axis: at most 32, or a power of two times that.</param>
        /// <param name="scale">The side of the grid, which is centered on the origin.</param>
        /// <param name="band">The distance of the shell in cells.</param>
        /// <param name="allocator">The allocator of the result.</param>
        /// <param name="wait">How to wait for the jobs.</param>
        public static async Task<TriangleMesh> RunAsync(TriangleBvh bvh, int resolution, double scale, double band,
            Allocator allocator, JobWait wait) {
            using var cells = await SelectCellsAsync(bvh, resolution, scale, band, wait);
            using var corners = new BrickMap(resolution + 1, Allocator.Persistent);
            using var cornerCells = new NativeList<int3>(Allocator.Persistent);
            await wait.For(new FindCorners { Cells = cells.AsArray(), Corners = corners, CornerCells = cornerCells }.Schedule());
            using var values = new NativeArray<float>(cornerCells.Length, Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
            await wait.For(new MeasureCorners {
                Bvh = bvh, Corners = cornerCells.AsArray(), Values = values, Size = resolution, Scale = (float)scale,
                Distance = (float)(band * scale / resolution), MaxDistance = (float)((band + 2) * scale / resolution)
            }.Schedule(values.Length, 256));
            using var dual = new NativeArray<float3>(cells.Length, Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
            using var crossings = new NativeArray<int3>(cells.Length, Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
            await wait.For(new Contour {
                Cells = cells.AsArray(), Corners = corners, Values = values, Vertices = dual, Crossings = crossings
            }.Schedule(cells.Length, 1024));

            using var map = new BrickMap(resolution, Allocator.Persistent);
            var mesh = new TriangleMesh(allocator);
            await wait.For(new Join {
                Cells = cells.AsArray(), Map = map, Dual = dual, Crossings = crossings, Size = resolution, Scale = (float)scale,
                Mesh = mesh
            }.Schedule());
            return mesh;
        }

        /// <summary>The cells of the full resolution around the shell.</summary>
        internal static async Task<NativeList<int3>> SelectCellsAsync(TriangleBvh bvh, int resolution, double scale, double band,
            JobWait wait) {
            int size = resolution;
            while (size > 32) {
                if (size % 2 != 0) {
                    throw new System.ArgumentException($"A grid of {resolution}³ cells has no base grid of 32³ or less.", nameof(resolution));
                }
                size /= 2;
            }
            var candidates = new NativeList<int3>(size * size * size, Allocator.Persistent);
            for (int x = 0; x < size; x++) {
                for (int y = 0; y < size; y++) {
                    for (int z = 0; z < size; z++) {
                        candidates.Add(new int3(x, y, z));
                    }
                }
            }
            using var keep = new NativeList<bool>(Allocator.Persistent);
            while (true) {
                keep.ResizeUninitialized(candidates.Length);
                await wait.For(new TestCells {
                    Bvh = bvh, Cells = candidates.AsArray(), Keep = keep.AsArray(), Size = size, Scale = (float)scale,
                    Distance = (float)(band * scale / resolution), Limit = (float)(HalfDiagonal * scale / size)
                }.Schedule(candidates.Length, 256));
                bool last = size >= resolution;
                var kept = new NativeList<int3>(candidates.Length, Allocator.Persistent);
                await wait.For(new KeepCells { Cells = candidates.AsArray(), Keep = keep.AsArray(), Kept = kept, Subdivide = !last }.Schedule());
                candidates.Dispose();
                candidates = kept;
                if (last) {
                    return candidates;
                }
                size *= 2;
            }
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct TestCells : IJobParallelFor {
            [ReadOnly] public TriangleBvh Bvh;
            [ReadOnly] public NativeArray<int3> Cells;
            [WriteOnly] public NativeArray<bool> Keep;
            public float Size, Scale, Distance, Limit;

            public void Execute(int i) {
                float3 p = (((float3)Cells[i] + 0.5f) / Size - 0.5f) * Scale;
                Keep[i] = Bvh.Closest(p, Distance + Limit, out float d, out _) && math.abs(d - Distance) < Limit;
            }
        }

        /// <summary>Keeps the marked cells in their order, or writes the 8 children of each.</summary>
        [BurstCompile(DisableSafetyChecks = true)]
        private struct KeepCells : IJob {
            [ReadOnly] public NativeArray<int3> Cells;
            [ReadOnly] public NativeArray<bool> Keep;
            public NativeList<int3> Kept;
            public bool Subdivide;

            public void Execute() {
                for (int i = 0; i < Cells.Length; i++) {
                    if (!Keep[i]) {
                        continue;
                    }
                    if (!Subdivide) {
                        Kept.Add(Cells[i]);
                        continue;
                    }
                    for (int k = 0; k < 8; k++) {
                        Kept.Add(2 * Cells[i] + Corner(k));
                    }
                }
            }
        }

        private static int3 Corner(int k) => new int3(k & 1, k >> 1 & 1, k >> 2);

        [BurstCompile(DisableSafetyChecks = true)]
        private struct FindCorners : IJob {
            [ReadOnly] public NativeArray<int3> Cells;
            public BrickMap Corners;
            public NativeList<int3> CornerCells;

            public void Execute() {
                for (int i = 0; i < Cells.Length; i++) {
                    for (int k = 0; k < 8; k++) {
                        int3 corner = Cells[i] + Corner(k);
                        if (Corners.TryAdd(corner, CornerCells.Length)) {
                            CornerCells.Add(corner);
                        }
                    }
                }
            }
        }

        /// <summary>The distance of each corner to the shell, negative between the shell and the mesh.</summary>
        [BurstCompile(DisableSafetyChecks = true)]
        private struct MeasureCorners : IJobParallelFor {
            [ReadOnly] public TriangleBvh Bvh;
            [ReadOnly] public NativeArray<int3> Corners;
            [WriteOnly] public NativeArray<float> Values;
            public float Size, Scale, Distance, MaxDistance;

            public void Execute(int i) {
                float3 p = ((float3)Corners[i] / Size - 0.5f) * Scale;
                // The corners of a kept cell are within 1.74 cells of the shell, so the limit only speeds up the search.
                Bvh.Closest(p, MaxDistance, out float d, out _);
                Values[i] = d - Distance;
            }
        }

        /// <summary>
        /// CuMesh's <c>simple_dual_contour</c>: the vertex of each cell, and the direction in which the surface crosses
        /// the far edge of the cell along each axis (1 outward, -1 inward, 0 not at all).
        /// </summary>
        [BurstCompile(DisableSafetyChecks = true)]
        private struct Contour : IJobParallelFor {
            [ReadOnly] public NativeArray<int3> Cells;
            [ReadOnly] public BrickMap Corners;
            [ReadOnly] public NativeArray<float> Values;
            [WriteOnly] public NativeArray<float3> Vertices;
            [WriteOnly] public NativeArray<int3> Crossings;

            public unsafe void Execute(int i) {
                int3 cell = Cells[i];
                float* values = stackalloc float[8];
                for (int k = 0; k < 8; k++) {
                    values[k] = Values[Corners.Find(cell + Corner(k))];
                }
                float3 sum = 0f;
                int count = 0;
                int3 crossing = 0;
                for (int axis = 0; axis < 3; axis++) {
                    int u = axis == 0 ? 1 : 0, v = axis == 2 ? 1 : 2;
                    for (int n = 0; n < 4; n++) {
                        int start = (n >> 1) << u | (n & 1) << v;
                        float a = values[start], b = values[start | 1 << axis];
                        if (a < 0f == b < 0f) {
                            continue;
                        }
                        float3 p = cell + Corner(start);
                        p[axis] += -a / (b - a);
                        sum += p;
                        count++;
                        if (n == 3) {
                            crossing[axis] = a < 0f ? 1 : -1;
                        }
                    }
                }
                Vertices[i] = count > 0 ? sum / count : (float3)cell + 0.5f;
                Crossings[i] = crossing;
            }
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct Join : IJob {
            [ReadOnly] public NativeArray<int3> Cells;
            public BrickMap Map;
            [ReadOnly] public NativeArray<float3> Dual;
            [ReadOnly] public NativeArray<int3> Crossings;
            public TriangleMesh Mesh;
            public float Size, Scale;

            public void Execute() {
                for (int i = 0; i < Cells.Length; i++) {
                    Map.TryAdd(Cells[i], i);
                }
                var quads = new NativeList<int4>(Cells.Length, Allocator.Temp);
                var indices = new NativeArray<int>(Cells.Length, Allocator.Temp);
                for (int i = 0; i < Cells.Length; i++) {
                    for (int axis = 0; axis < 3; axis++) {
                        int direction = Crossings[i][axis];
                        if (direction == 0) {
                            continue;
                        }
                        int4 quad = default;
                        for (int k = 0; k < 4; k++) {
                            quad[k] = Map.Find(Cells[i] + FlexibleDualGrid.EdgeNeighbor(axis, k));
                        }
                        if (math.any(quad < 0)) {
                            continue;
                        }
                        for (int k = 0; k < 4; k++) {
                            indices[quad[k]] = 1;
                        }
                        quads.Add(direction > 0 ? quad.xwzy : quad);
                    }
                }
                for (int i = 0; i < Cells.Length; i++) {
                    if (indices[i] != 0) {
                        indices[i] = Mesh.Vertices.Length;
                        Mesh.Vertices.Add((Dual[i] / Size - 0.5f) * Scale);
                    }
                }
                foreach (int4 quad in quads) {
                    int a = indices[quad.x], b = indices[quad.y], c = indices[quad.z], d = indices[quad.w];
                    // CuMesh scores the two ways to split a quad by how well their triangles align, but it reads one
                    // triangle of each way twice. The second way always scores zero, so it applies only if the score
                    // of the first way is zero too.
                    if (Area(a, b, c) > 0f) {
                        Mesh.Faces.Add(new int3(a, b, c));
                        Mesh.Faces.Add(new int3(a, c, d));
                    } else {
                        Mesh.Faces.Add(new int3(a, b, d));
                        Mesh.Faces.Add(new int3(d, b, c));
                    }
                }
            }

            private float Area(int a, int b, int c) {
                float3 origin = Mesh.Vertices[a];
                return math.length(math.cross(Mesh.Vertices[b] - origin, Mesh.Vertices[c] - origin));
            }
        }
    }
}
