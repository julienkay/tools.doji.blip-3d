using System;
using System.Threading.Tasks;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>Finds the closest point of a triangle mesh, as CuMesh's <c>cuBVH.unsigned_distance</c>.</summary>
    /// <remarks>
    /// The triangles are sorted along a Morton curve. Each node holds the boxes of 4 consecutive triangles or nodes of
    /// the level below, so the tree needs no links: the children of node i are 4i to 4i + 3. The faces of a decoded
    /// mesh are all about one voxel in size, for which this order gives tight boxes.
    /// </remarks>
    internal struct TriangleBvh : IDisposable {

        private struct Triangle {
            public float3 A, B, C;
        }

        /// <summary>The boxes of the 4 children of a node. A missing child has an empty box at infinity.</summary>
        private struct Boxes {
            public float4 MinX, MinY, MinZ, MaxX, MaxY, MaxZ;

            public void Set(int i, float3 min, float3 max) {
                MinX[i] = min.x;
                MinY[i] = min.y;
                MinZ[i] = min.z;
                MaxX[i] = max.x;
                MaxY[i] = max.y;
                MaxZ[i] = max.z;
            }

            public float3 Min => new float3(math.cmin(MinX), math.cmin(MinY), math.cmin(MinZ));

            public float3 Max => new float3(math.cmax(MaxX), math.cmax(MaxY), math.cmax(MaxZ));

            public float4 DistanceSq(float3 p) {
                float4 x = math.max(0f, math.max(MinX - p.x, p.x - MaxX));
                float4 y = math.max(0f, math.max(MinY - p.y, p.y - MaxY));
                float4 z = math.max(0f, math.max(MinZ - p.z, p.z - MaxZ));
                return x * x + y * y + z * z;
            }
        }

        private NativeArray<Triangle> _triangles;
        private NativeArray<Boxes> _nodes;

        /// <summary>The first node of each level. Level 0 holds the triangles, the last level one node.</summary>
        private FixedList128Bytes<int> _levels;

        public static async Task<TriangleBvh> BuildAsync(TriangleMesh mesh, Allocator allocator, JobWait wait) {
            int count = mesh.Faces.Length;
            if (count == 0) {
                throw new ArgumentException("The mesh has no faces.", nameof(mesh));
            }
            var bvh = new TriangleBvh {
                _triangles = new NativeArray<Triangle>(count, allocator, NativeArrayOptions.UninitializedMemory)
            };
            int total = 0, width = count;
            do {
                width = (width + 3) / 4;
                bvh._levels.Add(total);
                total += width;
            } while (width > 1);
            bvh._nodes = new NativeArray<Boxes>(total, allocator, NativeArrayOptions.UninitializedMemory);

            using var bounds = new NativeArray<float3>(2, Allocator.Persistent);
            await wait.For(new FindBounds { Vertices = mesh.Vertices.AsArray(), Bounds = bounds }.Schedule());
            using var keys = new NativeArray<uint>(count, Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
            await wait.For(new MakeKeys {
                Vertices = mesh.Vertices.AsArray(), Faces = mesh.Faces.AsArray(), Min = bounds[0],
                Scale = 1023f / math.max(math.cmax(bounds[1] - bounds[0]), 1e-20f), Keys = keys
            }.Schedule(count, 4096));
            using var order = new NativeArray<int>(count, Allocator.Persistent, NativeArrayOptions.UninitializedMemory);
            await wait.For(new SortKeys { Keys = keys, Order = order }.Schedule());
            await wait.For(new TakeTriangles {
                Vertices = mesh.Vertices.AsArray(), Faces = mesh.Faces.AsArray(), Order = order, Triangles = bvh._triangles
            }.Schedule(count, 4096));
            await wait.For(new FitBoxes { Triangles = bvh._triangles, Levels = bvh._levels, Nodes = bvh._nodes }.Schedule());
            return bvh;
        }

        public void Dispose() {
            _triangles.Dispose();
            _nodes.Dispose();
        }

        /// <summary>
        /// Finds the closest point of the mesh to <paramref name="p"/> if it is nearer than
        /// <paramref name="maxDistance"/>. A small limit makes the search faster.
        /// </summary>
        /// <returns>Whether the mesh is nearer than the limit. If not, <paramref name="distance"/> is the limit.</returns>
        public unsafe bool Closest(float3 p, float maxDistance, out float distance, out float3 point) {
            float best = maxDistance * maxDistance;
            point = default;
            bool found = false;
            // Each of the at most 16 levels leaves up to 3 nodes behind.
            int* nodes = stackalloc int[64];
            int* levels = stackalloc int[64];
            float* distances = stackalloc float[64];
            nodes[0] = 0;
            levels[0] = _levels.Length - 1;
            distances[0] = 0f;
            int top = 1;
            while (top > 0) {
                top--;
                if (distances[top] >= best) {
                    continue;
                }
                int node = nodes[top], level = levels[top];
                float4 d = _nodes[_levels[level] + node].DistanceSq(p);
                var order = new int4(0, 1, 2, 3);
                // Sorts the children from far to near, so the nearest is popped or tested first.
                FarFirst(ref d, ref order, 0, 1);
                FarFirst(ref d, ref order, 2, 3);
                FarFirst(ref d, ref order, 0, 2);
                FarFirst(ref d, ref order, 1, 3);
                FarFirst(ref d, ref order, 1, 2);
                if (level > 0) {
                    for (int i = 0; i < 4; i++) {
                        if (d[i] < best) {
                            nodes[top] = 4 * node + order[i];
                            levels[top] = level - 1;
                            distances[top++] = d[i];
                        }
                    }
                    continue;
                }
                for (int i = 3; i >= 0 && d[i] < best; i--) {
                    float3 q = ClosestPoint(_triangles[4 * node + order[i]], p);
                    float sq = math.distancesq(p, q);
                    if (sq < best) {
                        best = sq;
                        point = q;
                        found = true;
                    }
                }
            }
            distance = found ? math.sqrt(best) : maxDistance;
            return found;
        }

        private static void FarFirst(ref float4 d, ref int4 order, int i, int j) {
            if (d[i] < d[j]) {
                (d[i], d[j]) = (d[j], d[i]);
                (order[i], order[j]) = (order[j], order[i]);
            }
        }

        /// <summary>The closest point of a triangle, from the region of its plane that holds the point (Ericson,
        /// Real-Time Collision Detection, 5.1.5).</summary>
        private static float3 ClosestPoint(in Triangle t, float3 p) {
            float3 ab = t.B - t.A, ac = t.C - t.A, ap = p - t.A;
            float d1 = math.dot(ab, ap), d2 = math.dot(ac, ap);
            if (d1 <= 0f && d2 <= 0f) {
                return t.A;
            }
            float3 bp = p - t.B;
            float d3 = math.dot(ab, bp), d4 = math.dot(ac, bp);
            if (d3 >= 0f && d4 <= d3) {
                return t.B;
            }
            float vc = d1 * d4 - d3 * d2;
            if (vc <= 0f && d1 >= 0f && d3 <= 0f) {
                return t.A + ab * (d1 / (d1 - d3));
            }
            float3 cp = p - t.C;
            float d5 = math.dot(ab, cp), d6 = math.dot(ac, cp);
            if (d6 >= 0f && d5 <= d6) {
                return t.C;
            }
            float vb = d5 * d2 - d1 * d6;
            if (vb <= 0f && d2 >= 0f && d6 <= 0f) {
                return t.A + ac * (d2 / (d2 - d6));
            }
            float va = d3 * d6 - d5 * d4;
            if (va <= 0f && d4 - d3 >= 0f && d5 - d6 >= 0f) {
                return t.B + (t.C - t.B) * ((d4 - d3) / (d4 - d3 + (d5 - d6)));
            }
            float scale = 1f / (va + vb + vc);
            return t.A + ab * (vb * scale) + ac * (vc * scale);
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct FindBounds : IJob {
            [ReadOnly] public NativeArray<float3> Vertices;
            public NativeArray<float3> Bounds;

            public void Execute() {
                float3 min = float.PositiveInfinity, max = float.NegativeInfinity;
                for (int i = 0; i < Vertices.Length; i++) {
                    min = math.min(min, Vertices[i]);
                    max = math.max(max, Vertices[i]);
                }
                Bounds[0] = min;
                Bounds[1] = max;
            }
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct MakeKeys : IJobParallelFor {
            [ReadOnly] public NativeArray<float3> Vertices;
            [ReadOnly] public NativeArray<int3> Faces;
            [WriteOnly] public NativeArray<uint> Keys;
            public float3 Min;
            public float Scale;

            public void Execute(int f) {
                int3 t = Faces[f];
                float3 center = (Vertices[t.x] + Vertices[t.y] + Vertices[t.z]) / 3f;
                uint3 q = (uint3)math.clamp((center - Min) * Scale, 0f, 1023f);
                Keys[f] = Spread(q.x) << 2 | Spread(q.y) << 1 | Spread(q.z);
            }

            /// <summary>Puts two zero bits between the 10 bits of <paramref name="value"/>.</summary>
            private static uint Spread(uint value) {
                value = (value | value << 16) & 0x30000ffu;
                value = (value | value << 8) & 0x300f00fu;
                value = (value | value << 4) & 0x30c30c3u;
                return (value | value << 2) & 0x9249249u;
            }
        }

        /// <summary>The faces in ascending order of their 30-bit keys, by a stable radix sort.</summary>
        [BurstCompile(DisableSafetyChecks = true)]
        private struct SortKeys : IJob {
            [ReadOnly] public NativeArray<uint> Keys;
            public NativeArray<int> Order;

            public void Execute() {
                const int bits = 10, size = 1 << bits;
                var source = new NativeArray<int>(Keys.Length, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                for (int i = 0; i < source.Length; i++) {
                    source[i] = i;
                }
                var target = Order;
                var starts = new NativeArray<int>(size, Allocator.Temp);
                // Three passes, so the last one writes to Order.
                for (int shift = 0; shift < 3 * bits; shift += bits) {
                    for (int i = 0; i < size; i++) {
                        starts[i] = 0;
                    }
                    for (int i = 0; i < Keys.Length; i++) {
                        starts[(int)(Keys[i] >> shift & size - 1)]++;
                    }
                    int sum = 0;
                    for (int i = 0; i < size; i++) {
                        int count = starts[i];
                        starts[i] = sum;
                        sum += count;
                    }
                    for (int i = 0; i < source.Length; i++) {
                        int digit = (int)(Keys[source[i]] >> shift & size - 1);
                        target[starts[digit]++] = source[i];
                    }
                    (source, target) = (target, source);
                }
            }
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct TakeTriangles : IJobParallelFor {
            [ReadOnly] public NativeArray<float3> Vertices;
            [ReadOnly] public NativeArray<int3> Faces;
            [ReadOnly] public NativeArray<int> Order;
            [WriteOnly] public NativeArray<Triangle> Triangles;

            public void Execute(int i) {
                int3 t = Faces[Order[i]];
                Triangles[i] = new Triangle { A = Vertices[t.x], B = Vertices[t.y], C = Vertices[t.z] };
            }
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct FitBoxes : IJob {
            [ReadOnly] public NativeArray<Triangle> Triangles;
            public FixedList128Bytes<int> Levels;
            public NativeArray<Boxes> Nodes;

            public void Execute() {
                int below = Triangles.Length;
                for (int level = 0; level < Levels.Length; level++) {
                    int count = (below + 3) / 4;
                    for (int n = 0; n < count; n++) {
                        var boxes = new Boxes();
                        for (int i = 0; i < 4; i++) {
                            int child = 4 * n + i;
                            if (child >= below) {
                                boxes.Set(i, float.PositiveInfinity, float.NegativeInfinity);
                            } else if (level == 0) {
                                Triangle t = Triangles[child];
                                boxes.Set(i, math.min(t.A, math.min(t.B, t.C)), math.max(t.A, math.max(t.B, t.C)));
                            } else {
                                Boxes children = Nodes[Levels[level - 1] + child];
                                boxes.Set(i, children.Min, children.Max);
                            }
                        }
                        Nodes[Levels[level] + n] = boxes;
                    }
                    below = count;
                }
            }
        }
    }
}
