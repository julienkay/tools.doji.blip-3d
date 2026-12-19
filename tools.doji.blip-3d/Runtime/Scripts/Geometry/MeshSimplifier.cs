using System.Threading;
using System.Threading.Tasks;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>Reduces the number of triangles of a mesh by edge collapses, as CuMesh's <c>simplify</c>.</summary>
    /// <remarks>
    /// Each step gives every edge a cost: the quadric error at its midpoint, plus small terms for its length and for
    /// thin triangles. An edge collapses if its cost is below a threshold and the lowest of all edges around the faces
    /// it touches. So the collapses of a step never touch the same face and run in parallel. The threshold starts at
    /// 1e-8 and grows tenfold after each step that removed less than 1 % of the faces.
    /// </remarks>
    internal static class MeshSimplifier {

        private const float EdgeLengthWeight = 1e-2f;
        private const float SkinnyWeight = 1e-3f;
        private const double FirstThreshold = 1e-8;

        /// <summary>Simplifies <paramref name="mesh"/> in place to at most <paramref name="targetFaces"/> triangles.</summary>
        /// <returns>The number of steps.</returns>
        public static async Task<int> RunAsync(TriangleMesh mesh, int targetFaces, JobWait wait) {
            using var topology = new MeshEdges(Allocator.Persistent);
            using var boundary = new NativeList<bool>(Allocator.Persistent);
            using var quadrics = new NativeList<Quadric>(Allocator.Persistent);
            using var costs = new NativeList<float>(Allocator.Persistent);
            using var lowest = new NativeList<ulong>(Allocator.Persistent);
            using var vertexMap = new NativeList<int>(Allocator.Persistent);
            using var removed = new NativeList<bool>(Allocator.Persistent);
            double threshold = FirstThreshold;
            int steps = 0, faces = mesh.Faces.Length;
            // The last thresholds are far above any cost, so a mesh that stops shrinking there cannot shrink further.
            while (faces > targetFaces && threshold < 1e30) {
                int vertices = mesh.Vertices.Length;
                wait.ThrowIfCancelled();
                await topology.BuildAsync(mesh, wait);
                int edges = topology.Edges.Length;
                boundary.ResizeUninitialized(vertices);
                quadrics.ResizeUninitialized(vertices);
                costs.ResizeUninitialized(edges);
                lowest.ResizeUninitialized(vertices);
                vertexMap.ResizeUninitialized(vertices);
                removed.ResizeUninitialized(faces);
                await wait.For(new Prepare {
                    Edges = topology.Edges.AsArray(), FaceCounts = topology.FaceCounts.AsArray(), Boundary = boundary.AsArray(),
                    Lowest = lowest.AsArray(), VertexMap = vertexMap.AsArray(), Removed = removed.AsArray()
                }.Schedule());
                await wait.For(new SumPlanes {
                    Vertices = mesh.Vertices.AsArray(), Faces = mesh.Faces.AsArray(), Offsets = topology.FaceOffsets.AsArray(),
                    VertexFaces = topology.VertexFaces.AsArray(), Quadrics = quadrics.AsArray()
                }.Schedule(vertices, 1024));
                await wait.For(new MeasureEdges {
                    Vertices = mesh.Vertices.AsArray(), Faces = mesh.Faces.AsArray(), Offsets = topology.FaceOffsets.AsArray(),
                    VertexFaces = topology.VertexFaces.AsArray(), Edges = topology.Edges.AsArray(), Boundary = boundary.AsArray(),
                    Quadrics = quadrics.AsArray(), Costs = costs.AsArray(), Lowest = lowest.AsArray()
                }.Schedule(edges, 512));
                await wait.For(new Collapse {
                    Vertices = mesh.Vertices.AsArray(), Faces = mesh.Faces.AsArray(), Offsets = topology.FaceOffsets.AsArray(),
                    VertexFaces = topology.VertexFaces.AsArray(), Edges = topology.Edges.AsArray(), Boundary = boundary.AsArray(),
                    Costs = costs.AsArray(), Lowest = lowest.AsArray(), Threshold = (float)threshold,
                    VertexMap = vertexMap.AsArray(), Removed = removed.AsArray()
                }.Schedule(edges, 1024));
                await wait.For(new Compact { Mesh = mesh, VertexMap = vertexMap.AsArray(), Removed = removed.AsArray() }.Schedule());
                steps++;
                int left = mesh.Faces.Length;
                if (left > targetFaces && (faces - left) / (double)faces < 1e-2) {
                    threshold *= 10;
                }
                faces = left;
            }
            return steps;
        }

        /// <summary>The sum of the squared distances to a set of planes, as a symmetric 4 x 4 matrix.</summary>
        private struct Quadric {
            public float4 Diagonal;

            /// <summary>The elements xy, xz, xw.</summary>
            public float3 X;

            /// <summary>The elements yz, yw, zw.</summary>
            public float3 Y;

            public void Add(float4 p) {
                Diagonal += p * p;
                X += p.x * p.yzw;
                Y += new float3(p.y * p.z, p.y * p.w, p.z * p.w);
            }

            public static float Evaluate(in Quadric a, in Quadric b, float3 p) {
                float4 diagonal = a.Diagonal + b.Diagonal;
                float3 x = a.X + b.X, y = a.Y + b.Y;
                return math.dot(diagonal, new float4(p * p, 1f)) +
                    2f * (x.x * p.x * p.y + x.y * p.x * p.z + x.z * p.x + y.x * p.y * p.z + y.y * p.y + y.z * p.z);
            }
        }

        /// <summary>Orders edges by cost, then by index: the cost bits above the index, as CuMesh packs them.</summary>
        private static ulong Pack(int edge, float cost) {
            uint bits = math.isnan(cost) ? 0x7fc00000u : math.asuint(cost);
            return (ulong)bits << 32 | (uint)edge;
        }

        /// <summary>The place of the vertex that replaces an edge: its boundary end, or else its midpoint.</summary>
        private static float3 Target(float3 a, float3 b, bool boundaryA, bool boundaryB) =>
            boundaryA == boundaryB ? a * 0.5f + b * 0.5f : boundaryA ? a : b;

        [BurstCompile(DisableSafetyChecks = true)]
        private struct Prepare : IJob {
            [ReadOnly] public NativeArray<int2> Edges;
            [ReadOnly] public NativeArray<int> FaceCounts;
            public NativeArray<bool> Boundary;
            public NativeArray<ulong> Lowest;
            public NativeArray<int> VertexMap;
            public NativeArray<bool> Removed;

            public void Execute() {
                for (int v = 0; v < Boundary.Length; v++) {
                    Boundary[v] = false;
                    Lowest[v] = ulong.MaxValue;
                    VertexMap[v] = 0;
                }
                for (int f = 0; f < Removed.Length; f++) {
                    Removed[f] = false;
                }
                for (int e = 0; e < Edges.Length; e++) {
                    if (FaceCounts[e] == 1) {
                        Boundary[Edges[e].x] = true;
                        Boundary[Edges[e].y] = true;
                    }
                }
            }
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct SumPlanes : IJobParallelFor {
            [ReadOnly] public NativeArray<float3> Vertices;
            [ReadOnly] public NativeArray<int3> Faces;
            [ReadOnly] public NativeArray<int> Offsets;
            [ReadOnly] public NativeArray<int> VertexFaces;
            [WriteOnly] public NativeArray<Quadric> Quadrics;

            public void Execute(int v) {
                var sum = new Quadric();
                for (int i = Offsets[v]; i < Offsets[v + 1]; i++) {
                    int3 t = Faces[VertexFaces[i]];
                    float3 a = Vertices[t.x];
                    float3 n = math.cross(Vertices[t.y] - a, Vertices[t.z] - a);
                    n *= math.rsqrt(math.lengthsq(n));
                    sum.Add(new float4(n, -math.dot(n, a)));
                }
                Quadrics[v] = sum;
            }
        }

        /// <summary>The cost of each edge, and the lowest packed cost of the edges at each vertex.</summary>
        [BurstCompile(DisableSafetyChecks = true)]
        private struct MeasureEdges : IJobParallelFor {
            [ReadOnly] public NativeArray<float3> Vertices;
            [ReadOnly] public NativeArray<int3> Faces;
            [ReadOnly] public NativeArray<int> Offsets;
            [ReadOnly] public NativeArray<int> VertexFaces;
            [ReadOnly] public NativeArray<int2> Edges;
            [ReadOnly] public NativeArray<bool> Boundary;
            [ReadOnly] public NativeArray<Quadric> Quadrics;
            [WriteOnly] public NativeArray<float> Costs;
            [NativeDisableParallelForRestriction] public NativeArray<ulong> Lowest;

            public void Execute(int e) {
                int2 edge = Edges[e];
                float cost = Cost(edge);
                Costs[e] = cost;
                ulong packed = Pack(e, cost);
                Lower(edge.x, packed);
                Lower(edge.y, packed);
            }

            private float Cost(int2 edge) {
                float3 a = Vertices[edge.x], b = Vertices[edge.y];
                float3 target = Target(a, b, Boundary[edge.x], Boundary[edge.y]);
                float lengthSq = math.lengthsq(b - a);
                float cost = Quadric.Evaluate(Quadrics[edge.x], Quadrics[edge.y], target) + EdgeLengthWeight * lengthSq;
                float skinny = 0f;
                int count = 0;
                if (!Check(edge.x, edge.y, target, ref skinny, ref count) || !Check(edge.y, edge.x, target, ref skinny, ref count)) {
                    return float.PositiveInfinity;
                }
                return count > 0 ? cost + SkinnyWeight * (skinny / count) * lengthSq : cost;
            }

            /// <summary>Moves a vertex to the target in each of its faces that stays.</summary>
            /// <returns>Whether no face turns over.</returns>
            private bool Check(int vertex, int other, float3 target, ref float skinny, ref int count) {
                for (int i = Offsets[vertex]; i < Offsets[vertex + 1]; i++) {
                    int3 t = Faces[VertexFaces[i]];
                    if (math.any(t == other)) {
                        continue;
                    }
                    float3 a = Vertices[t.x], b = Vertices[t.y], c = Vertices[t.z];
                    float3 before = math.cross(b - a, c - a);
                    a = t.x == vertex ? target : a;
                    b = t.y == vertex ? target : b;
                    c = t.z == vertex ? target : c;
                    float3 after = math.cross(b - a, c - a);
                    if (math.dot(before, after) < 0f) {
                        return false;
                    }
                    float sides = math.max(math.lengthsq(c - b) + math.lengthsq(b - a) + math.lengthsq(c - a), 1e-12f);
                    // 1 for an equilateral triangle, 0 for a degenerate one.
                    float shape = 2f * math.sqrt(3f) * math.length(after) / sides;
                    skinny += 1f - math.saturate(shape);
                    count++;
                }
                return true;
            }

            private unsafe void Lower(int vertex, ulong packed) {
                ref long slot = ref UnsafeUtility.ArrayElementAsRef<long>(Lowest.GetUnsafePtr(), vertex);
                long current = Interlocked.Read(ref slot);
                while (packed < (ulong)current) {
                    long seen = Interlocked.CompareExchange(ref slot, (long)packed, current);
                    if (seen == current) {
                        return;
                    }
                    current = seen;
                }
            }
        }

        /// <summary>
        /// Collapses each edge that is the cheapest around all faces of its two vertices. No other collapse of the step
        /// touches those faces, so the writes of two edges never meet.
        /// </summary>
        [BurstCompile(DisableSafetyChecks = true)]
        private struct Collapse : IJobParallelFor {
            [NativeDisableParallelForRestriction] public NativeArray<float3> Vertices;
            [NativeDisableParallelForRestriction] public NativeArray<int3> Faces;
            [ReadOnly] public NativeArray<int> Offsets;
            [ReadOnly] public NativeArray<int> VertexFaces;
            [ReadOnly] public NativeArray<int2> Edges;
            [ReadOnly] public NativeArray<bool> Boundary;
            [ReadOnly] public NativeArray<float> Costs;
            [ReadOnly] public NativeArray<ulong> Lowest;
            public float Threshold;

            /// <summary>Set to 1 for a vertex that is gone.</summary>
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<int> VertexMap;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<bool> Removed;

            public void Execute(int e) {
                if (Costs[e] > Threshold) {
                    return;
                }
                int2 edge = Edges[e];
                ulong packed = Pack(e, Costs[e]);
                if (Lowest[edge.x] != packed || Lowest[edge.y] != packed || !IsLowest(edge.x, packed) || !IsLowest(edge.y, packed)) {
                    return;
                }
                Vertices[edge.x] = Target(Vertices[edge.x], Vertices[edge.y], Boundary[edge.x], Boundary[edge.y]);
                VertexMap[edge.y] = 1;
                for (int i = Offsets[edge.y]; i < Offsets[edge.y + 1]; i++) {
                    int f = VertexFaces[i];
                    int3 t = Faces[f];
                    if (math.any(t == edge.x)) {
                        Removed[f] = true;
                    }
                    Faces[f] = math.select(t, edge.x, t == edge.y);
                }
            }

            private bool IsLowest(int vertex, ulong packed) {
                for (int i = Offsets[vertex]; i < Offsets[vertex + 1]; i++) {
                    // Another thread may replace a corner of this face at the same time. It then collapses a cheaper
                    // edge, and both the old and the new corner have the cost of that edge, so the answer is the same.
                    int3 t = Faces[VertexFaces[i]];
                    if (Lowest[t.x] < packed || Lowest[t.y] < packed || Lowest[t.z] < packed) {
                        return false;
                    }
                }
                return true;
            }
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct Compact : IJob {
            public TriangleMesh Mesh;
            public NativeArray<int> VertexMap;
            [ReadOnly] public NativeArray<bool> Removed;

            public void Execute() {
                int vertices = 0, faces = 0;
                for (int v = 0; v < VertexMap.Length; v++) {
                    bool gone = VertexMap[v] != 0;
                    VertexMap[v] = vertices;
                    if (!gone) {
                        Mesh.Vertices[vertices++] = Mesh.Vertices[v];
                    }
                }
                for (int f = 0; f < Removed.Length; f++) {
                    if (!Removed[f]) {
                        int3 t = Mesh.Faces[f];
                        Mesh.Faces[faces++] = new int3(VertexMap[t.x], VertexMap[t.y], VertexMap[t.z]);
                    }
                }
                Mesh.Vertices.ResizeUninitialized(vertices);
                Mesh.Faces.ResizeUninitialized(faces);
            }
        }
    }
}
