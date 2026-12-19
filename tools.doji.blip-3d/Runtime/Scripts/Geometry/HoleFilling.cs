using System.Threading.Tasks;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>Closes small holes with a fan around the center of their border, as CuMesh's <c>fill_holes</c>.</summary>
    /// <remarks>
    /// A boundary edge has one face. Two boundary edges join at a vertex that has no other boundary edge and no edge
    /// of three or more faces. A joined group is a loop if each of its edges continues at both ends. A loop shorter
    /// than <see cref="MaxPerimeter"/> gets one vertex, the mean of the midpoints of its edges, and one face per edge.
    /// The new faces have no consistent winding.
    /// </remarks>
    [BurstCompile]
    internal struct HoleFilling : IJob {

        /// <summary>The perimeter limit of TRELLIS.2, for a mesh in a unit cube.</summary>
        public const float DefaultMaxPerimeter = 3e-2f;

        public TriangleMesh Mesh;
        [ReadOnly] public MeshEdges Topology;
        public float MaxPerimeter;

        public static async Task RunAsync(TriangleMesh mesh, JobWait wait, float maxPerimeter = DefaultMaxPerimeter) {
            using var topology = new MeshEdges(Allocator.Persistent);
            await topology.BuildAsync(mesh, wait);
            await wait.For(new HoleFilling { Mesh = mesh, Topology = topology, MaxPerimeter = maxPerimeter }.Schedule());
        }

        public void Execute() {
            int vertexCount = Mesh.Vertices.Length;
            var boundaries = new NativeList<int2>(Allocator.Temp);
            var counts = new NativeArray<int>(vertexCount, Allocator.Temp);
            var blocked = new NativeArray<bool>(vertexCount, Allocator.Temp);
            for (int e = 0; e < Topology.Edges.Length; e++) {
                int2 edge = Topology.Edges[e];
                if (Topology.FaceCounts[e] == 1) {
                    boundaries.Add(edge);
                    counts[edge.x]++;
                    counts[edge.y]++;
                } else if (Topology.FaceCounts[e] > 2) {
                    blocked[edge.x] = true;
                    blocked[edge.y] = true;
                }
            }
            if (boundaries.Length == 0) {
                return;
            }

            // The first edge of a group leads it.
            var leaders = new NativeArray<int>(boundaries.Length, Allocator.Temp);
            for (int b = 0; b < leaders.Length; b++) {
                leaders[b] = b;
            }
            var first = new NativeArray<int>(vertexCount, Allocator.Temp);
            for (int b = 0; b < boundaries.Length; b++) {
                for (int k = 0; k < 2; k++) {
                    int v = boundaries[b][k];
                    if (blocked[v] || counts[v] != 2) {
                        continue;
                    }
                    if (first[v] == 0) {
                        first[v] = b + 1;
                    } else {
                        int p = Leader(leaders, first[v] - 1), q = Leader(leaders, b);
                        leaders[math.max(p, q)] = math.min(p, q);
                    }
                }
            }

            // The number of edges of a group at each vertex. An edge continues where there are two or more.
            var ends = new NativeHashMap<int2, int>(2 * boundaries.Length, Allocator.Temp);
            for (int b = 0; b < boundaries.Length; b++) {
                leaders[b] = Leader(leaders, b);
                for (int k = 0; k < 2; k++) {
                    var key = new int2(boundaries[b][k], leaders[b]);
                    ends.TryGetValue(key, out int n);
                    ends[key] = n + 1;
                }
            }
            var open = new NativeArray<bool>(boundaries.Length, Allocator.Temp);
            var perimeters = new NativeArray<float>(boundaries.Length, Allocator.Temp);
            var sums = new NativeArray<float4>(boundaries.Length, Allocator.Temp);
            for (int b = 0; b < boundaries.Length; b++) {
                int group = leaders[b];
                int2 edge = boundaries[b];
                if (ends[new int2(edge.x, group)] < 2 || ends[new int2(edge.y, group)] < 2) {
                    open[group] = true;
                }
                float3 p = Mesh.Vertices[edge.x], q = Mesh.Vertices[edge.y];
                perimeters[group] += math.distance(p, q);
                sums[group] += new float4((p + q) * 0.5f, 1f);
            }

            var centers = new NativeArray<int>(boundaries.Length, Allocator.Temp);
            for (int b = 0; b < boundaries.Length; b++) {
                if (leaders[b] == b && !open[b] && perimeters[b] < MaxPerimeter) {
                    centers[b] = Mesh.Vertices.Length;
                    Mesh.Vertices.Add(sums[b].xyz / sums[b].w);
                }
            }
            for (int b = 0; b < boundaries.Length; b++) {
                int center = centers[leaders[b]];
                if (center > 0) {
                    Mesh.Faces.Add(new int3(boundaries[b].y, boundaries[b].x, center));
                }
            }
        }

        private static int Leader(NativeArray<int> leaders, int i) {
            while (leaders[i] != i) {
                leaders[i] = leaders[leaders[i]];
                i = leaders[i];
            }
            return i;
        }
    }
}
