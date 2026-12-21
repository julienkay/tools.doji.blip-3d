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
    ///
    /// Two shortcuts give the costs of CuMesh, bit for bit, with less work. An edge whose quadric and length terms are
    /// already above the threshold cannot collapse, and its cost stays above that of any edge that can, so the fold
    /// and thin-triangle checks are skipped for it. And an edge keeps the cost of the previous step when no face
    /// around its two vertices changed: each collapse marks the vertices of the faces around both of its ends.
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
            using var lowest = new NativeList<ulong>(Allocator.Persistent);
            using var vertexMap = new NativeList<int>(Allocator.Persistent);
            using var removed = new NativeList<bool>(Allocator.Persistent);
            // Per vertex: touched by a collapse of this step; then, in the new numbering, touched in the last step and
            // the index of the vertex before the compaction.
            using var marked = new NativeList<bool>(Allocator.Persistent);
            using var dirty = new NativeList<bool>(Allocator.Persistent);
            using var oldIndex = new NativeList<int>(Allocator.Persistent);
            using var previousEdgeOffsets = new NativeList<int>(Allocator.Persistent);
            // This step's and the previous step's values, swapped after each step.
            using var quadricsA = new NativeList<Quadric>(Allocator.Persistent);
            using var quadricsB = new NativeList<Quadric>(Allocator.Persistent);
            using var costsA = new NativeList<float>(Allocator.Persistent);
            using var costsB = new NativeList<float>(Allocator.Persistent);
            using var exactA = new NativeList<bool>(Allocator.Persistent);
            using var exactB = new NativeList<bool>(Allocator.Persistent);
            var quadrics = (quadricsA, quadricsB);
            var costs = (costsA, costsB);
            var exact = (exactA, exactB);
            double threshold = FirstThreshold;
            int steps = 0, faces = mesh.Faces.Length;
            // The last thresholds are far above any cost, so a mesh that stops shrinking there cannot shrink further.
            while (faces > targetFaces && threshold < 1e30) {
                int vertices = mesh.Vertices.Length;
                bool reuse = steps > 0;
                wait.ThrowIfCancelled();
                await topology.BuildAsync(mesh, wait);
                int edges = topology.Edges.Length;
                boundary.ResizeUninitialized(vertices);
                quadrics.Item1.ResizeUninitialized(vertices);
                costs.Item1.ResizeUninitialized(edges);
                exact.Item1.ResizeUninitialized(edges);
                lowest.ResizeUninitialized(vertices);
                vertexMap.ResizeUninitialized(vertices);
                removed.ResizeUninitialized(faces);
                marked.ResizeUninitialized(vertices);
                if (!reuse) {
                    dirty.ResizeUninitialized(vertices);
                    oldIndex.ResizeUninitialized(vertices);
                }
                await wait.For(new Prepare {
                    Edges = topology.Edges.AsArray(), FaceCounts = topology.FaceCounts.AsArray(), Boundary = boundary.AsArray(),
                    Lowest = lowest.AsArray(), VertexMap = vertexMap.AsArray(), Removed = removed.AsArray(), Marked = marked.AsArray()
                }.Schedule());
                await wait.For(new SumPlanes {
                    Vertices = mesh.Vertices.AsArray(), Faces = mesh.Faces.AsArray(), Offsets = topology.FaceOffsets.AsArray(),
                    VertexFaces = topology.VertexFaces.AsArray(), Quadrics = quadrics.Item1.AsArray(),
                    Reuse = reuse, Dirty = dirty.AsArray(), OldIndex = oldIndex.AsArray(), PreviousQuadrics = quadrics.Item2.AsArray()
                }.Schedule(vertices, 1024));
                await wait.For(new MeasureEdges {
                    Vertices = mesh.Vertices.AsArray(), Faces = mesh.Faces.AsArray(), Offsets = topology.FaceOffsets.AsArray(),
                    VertexFaces = topology.VertexFaces.AsArray(), Edges = topology.Edges.AsArray(), Boundary = boundary.AsArray(),
                    Quadrics = quadrics.Item1.AsArray(), Costs = costs.Item1.AsArray(), Exact = exact.Item1.AsArray(),
                    Lowest = lowest.AsArray(), Threshold = (float)threshold,
                    Reuse = reuse, Dirty = dirty.AsArray(), OldIndex = oldIndex.AsArray(), EdgeOffsets = topology.EdgeOffsets.AsArray(),
                    PreviousEdgeOffsets = previousEdgeOffsets.AsArray(), PreviousCosts = costs.Item2.AsArray(),
                    PreviousExact = exact.Item2.AsArray()
                }.Schedule(edges, 512));
                await wait.For(new Collapse {
                    Vertices = mesh.Vertices.AsArray(), Faces = mesh.Faces.AsArray(), Offsets = topology.FaceOffsets.AsArray(),
                    VertexFaces = topology.VertexFaces.AsArray(), Edges = topology.Edges.AsArray(), Boundary = boundary.AsArray(),
                    Costs = costs.Item1.AsArray(), Lowest = lowest.AsArray(), Threshold = (float)threshold,
                    VertexMap = vertexMap.AsArray(), Removed = removed.AsArray(), Marked = marked.AsArray()
                }.Schedule(edges, 1024));
                previousEdgeOffsets.CopyFrom(topology.EdgeOffsets.AsArray());
                await wait.For(new Compact {
                    Mesh = mesh, VertexMap = vertexMap.AsArray(), Removed = removed.AsArray(), Marked = marked.AsArray(),
                    Dirty = dirty.AsArray(), OldIndex = oldIndex.AsArray()
                }.Schedule());
                quadrics = (quadrics.Item2, quadrics.Item1);
                costs = (costs.Item2, costs.Item1);
                exact = (exact.Item2, exact.Item1);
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
            public NativeArray<bool> Marked;

            public void Execute() {
                for (int v = 0; v < Boundary.Length; v++) {
                    Marked[v] = false;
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

            /// <summary>Whether a vertex that no collapse touched takes its quadric of the previous step.</summary>
            public bool Reuse;
            [ReadOnly] public NativeArray<bool> Dirty;
            [ReadOnly] public NativeArray<int> OldIndex;
            [ReadOnly] public NativeArray<Quadric> PreviousQuadrics;

            public void Execute(int v) {
                if (Reuse && !Dirty[v]) {
                    Quadrics[v] = PreviousQuadrics[OldIndex[v]];
                    return;
                }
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

            /// <summary>Whether the cost is the full one. Otherwise it is a lower bound above the threshold.</summary>
            [WriteOnly] public NativeArray<bool> Exact;
            [NativeDisableParallelForRestriction] public NativeArray<ulong> Lowest;
            public float Threshold;

            /// <summary>Whether an edge between two vertices that no collapse touched takes its cost of the previous step.</summary>
            public bool Reuse;
            [ReadOnly] public NativeArray<bool> Dirty;
            [ReadOnly] public NativeArray<int> OldIndex;
            [ReadOnly] public NativeArray<int> EdgeOffsets;
            [ReadOnly] public NativeArray<int> PreviousEdgeOffsets;
            [ReadOnly] public NativeArray<float> PreviousCosts;
            [ReadOnly] public NativeArray<bool> PreviousExact;

            public void Execute(int e) {
                int2 edge = Edges[e];
                float cost;
                bool exact;
                if (!(Reuse && !Dirty[edge.x] && !Dirty[edge.y] && Previous(e, edge.x, out cost, out exact))) {
                    cost = Cost(edge, out exact);
                }
                Costs[e] = cost;
                Exact[e] = exact;
                ulong packed = Pack(e, cost);
                Lower(edge.x, packed);
                Lower(edge.y, packed);
            }

            /// <summary>
            /// The cost of the same edge in the previous step, if it holds at this threshold. The faces around both
            /// vertices did not change, and the compaction kept their order, so the edges of a vertex keep their order too.
            /// </summary>
            private bool Previous(int e, int x, out float cost, out bool exact) {
                int old = PreviousEdgeOffsets[OldIndex[x]] + e - EdgeOffsets[x];
                cost = PreviousCosts[old];
                exact = PreviousExact[old];
                return exact || cost > Threshold;
            }

            private float Cost(int2 edge, out bool exact) {
                float3 a = Vertices[edge.x], b = Vertices[edge.y];
                float3 target = Target(a, b, Boundary[edge.x], Boundary[edge.y]);
                float lengthSq = math.lengthsq(b - a);
                float cost = Quadric.Evaluate(Quadrics[edge.x], Quadrics[edge.y], target) + EdgeLengthWeight * lengthSq;
                // The other terms only add, so the edge cannot collapse, and it stays above every edge that can.
                exact = !(cost > Threshold);
                if (!exact) {
                    return cost;
                }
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

            /// <summary>Set for each vertex of a face around a collapsed edge: its costs change.</summary>
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<bool> Marked;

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
                for (int i = Offsets[edge.x]; i < Offsets[edge.x + 1]; i++) {
                    Mark(Faces[VertexFaces[i]]);
                }
                for (int i = Offsets[edge.y]; i < Offsets[edge.y + 1]; i++) {
                    int f = VertexFaces[i];
                    int3 t = Faces[f];
                    Mark(t);
                    if (math.any(t == edge.x)) {
                        Removed[f] = true;
                    }
                    Faces[f] = math.select(t, edge.x, t == edge.y);
                }
            }

            private void Mark(int3 t) {
                Marked[t.x] = true;
                Marked[t.y] = true;
                Marked[t.z] = true;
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
            [ReadOnly] public NativeArray<bool> Marked;
            [WriteOnly] public NativeArray<bool> Dirty;
            [WriteOnly] public NativeArray<int> OldIndex;

            public void Execute() {
                int vertices = 0, faces = 0;
                for (int v = 0; v < VertexMap.Length; v++) {
                    bool gone = VertexMap[v] != 0;
                    VertexMap[v] = vertices;
                    if (!gone) {
                        Dirty[vertices] = Marked[v];
                        OldIndex[vertices] = v;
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
