using System;
using System.Threading.Tasks;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Groups the faces of a mesh into connected charts of similar normals, as CuMesh's <c>compute_charts</c> with the
    /// settings of TRELLIS.2: one global iteration without refinement.
    /// </summary>
    /// <remarks>
    /// Each face starts as a chart. Two charts that share an edge have a cost: the half angle of the cone around both
    /// normal cones, plus small terms for their area and the length of their border. Each step merges every pair whose
    /// cost is the lowest for both charts and at most <see cref="MaxConeHalfAngle"/>. Only edges of two faces join
    /// charts. The charts are in the order of their first face.
    /// </remarks>
    internal struct ChartClustering : IDisposable {

        private const float MaxConeHalfAngle = math.PI / 2;
        private const float AreaWeight = 0.1f;
        private const float PerimeterWeight = 1e-4f;

        /// <summary>The corners of the faces, grouped by chart, as indices into the vertices of their chart.</summary>
        public NativeList<int> Indices;

        /// <summary>The start of the corners of each chart in <see cref="Indices"/>, then their total.</summary>
        public NativeList<int> IndexOffsets;

        /// <summary>The mesh vertex of each chart vertex, ascending within a chart.</summary>
        public NativeList<int> VertexMap;

        /// <summary>The start of the vertices of each chart in <see cref="VertexMap"/>, then their total.</summary>
        public NativeList<int> VertexOffsets;

        public int Count => IndexOffsets.Length - 1;

        public static async Task<ChartClustering> ComputeAsync(TriangleMesh mesh, Allocator allocator, JobWait wait) {
            using var topology = new MeshEdges(Allocator.Persistent);
            await topology.BuildAsync(mesh, wait);
            using var charts = new NativeArray<int>(mesh.Faces.Length, Allocator.Persistent);
            var result = new ChartClustering {
                Indices = new NativeList<int>(allocator), IndexOffsets = new NativeList<int>(allocator),
                VertexMap = new NativeList<int>(allocator), VertexOffsets = new NativeList<int>(allocator)
            };
            await wait.For(new Merge {
                Vertices = mesh.Vertices.AsArray(), Faces = mesh.Faces.AsArray(), Topology = topology, Charts = charts
            }.Schedule());
            await wait.For(new Split { Faces = mesh.Faces.AsArray(), VertexCount = mesh.Vertices.Length, Charts = charts, Result = result }.Schedule());
            return result;
        }

        public void Dispose() {
            Indices.Dispose();
            IndexOffsets.Dispose();
            VertexMap.Dispose();
            VertexOffsets.Dispose();
        }

        /// <summary>Two adjacent charts and the length of their shared border.</summary>
        private struct Link : IComparable<Link> {
            public int2 Charts;
            public float Length;

            public int CompareTo(Link other) =>
                Charts.x != other.Charts.x ? Charts.x.CompareTo(other.Charts.x) : Charts.y.CompareTo(other.Charts.y);
        }

        /// <summary>Writes the chart of each face.</summary>
        [BurstCompile(DisableSafetyChecks = true)]
        private struct Merge : IJob {
            [ReadOnly] public NativeArray<float3> Vertices;
            [ReadOnly] public NativeArray<int3> Faces;
            [ReadOnly] public MeshEdges Topology;
            public NativeArray<int> Charts;

            public void Execute() {
                int count = Faces.Length;
                var normals = new NativeArray<float3>(count, Allocator.Temp);
                // Per chart: the sum of the unit normals of its faces with its area, and the cone around the normals.
                var sums = new NativeArray<float4>(count, Allocator.Temp);
                var cones = new NativeArray<float4>(count, Allocator.Temp);
                var perimeters = new NativeArray<float>(count, Allocator.Temp);
                var cheapest = new NativeArray<int>(count, Allocator.Temp);
                var map = new NativeArray<int>(count, Allocator.Temp);
                for (int f = 0; f < count; f++) {
                    int3 t = Faces[f];
                    float3 n = math.cross(Vertices[t.y] - Vertices[t.x], Vertices[t.z] - Vertices[t.x]);
                    float length = math.length(n);
                    normals[f] = n / length;
                    sums[f] = new float4(normals[f], 0.5f * length);
                    Charts[f] = f;
                }
                var links = new NativeList<Link>(2 * count, Allocator.Temp);
                AddLinks(links);
                var costs = new NativeList<float>(links.Length, Allocator.Temp);
                while (Reduce(links)) {
                    FitCones(normals, sums, cones, count);
                    for (int c = 0; c < count; c++) {
                        perimeters[c] = 0f;
                        cheapest[c] = -1;
                        map[c] = c;
                    }
                    foreach (Link link in links) {
                        perimeters[link.Charts.x] += link.Length;
                        perimeters[link.Charts.y] += link.Length;
                    }
                    costs.ResizeUninitialized(links.Length);
                    for (int e = 0; e < links.Length; e++) {
                        int2 pair = links[e].Charts;
                        float area = sums[pair.x].w + sums[pair.y].w;
                        float perimeter = perimeters[pair.x] + perimeters[pair.y] - 2 * links[e].Length;
                        costs[e] = JoinedHalfAngle(cones[pair.x], cones[pair.y]) + AreaWeight * area +
                            PerimeterWeight * (perimeter * perimeter / area);
                        // The links are in ascending order, so of equal costs the first one stays.
                        for (int k = 0; k < 2; k++) {
                            if (cheapest[pair[k]] < 0 || costs[e] < costs[cheapest[pair[k]]]) {
                                cheapest[pair[k]] = e;
                            }
                        }
                    }
                    bool merged = false;
                    for (int e = 0; e < links.Length; e++) {
                        int2 pair = links[e].Charts;
                        if (costs[e] <= MaxConeHalfAngle && cheapest[pair.x] == e && cheapest[pair.y] == e) {
                            map[pair.y] = pair.x;
                            sums[pair.x] += sums[pair.y];
                            merged = true;
                        }
                    }
                    if (!merged) {
                        break;
                    }
                    count = Renumber(map, sums, count);
                    for (int f = 0; f < Charts.Length; f++) {
                        Charts[f] = map[Charts[f]];
                    }
                    for (int e = 0; e < links.Length; e++) {
                        Link link = links[e];
                        link.Charts = new int2(map[link.Charts.x], map[link.Charts.y]);
                        links[e] = link;
                    }
                }
            }

            /// <summary>One link per edge of two faces, between the charts of the single faces.</summary>
            private void AddLinks(NativeList<Link> links) {
                for (int e = 0; e < Topology.Edges.Length; e++) {
                    if (Topology.FaceCounts[e] != 2) {
                        continue;
                    }
                    int2 edge = Topology.Edges[e];
                    int2 pair = default;
                    int found = 0;
                    for (int i = Topology.FaceOffsets[edge.x]; i < Topology.FaceOffsets[edge.x + 1] && found < 2; i++) {
                        int f = Topology.VertexFaces[i];
                        if (math.any(Faces[f] == edge.y)) {
                            pair[found++] = f;
                        }
                    }
                    links.Add(new Link { Charts = pair, Length = math.distance(Vertices[edge.x], Vertices[edge.y]) });
                }
            }

            /// <summary>Drops the links within a chart, joins those of the same two charts and sorts them.</summary>
            /// <returns>Whether links remain.</returns>
            private static bool Reduce(NativeList<Link> links) {
                int count = 0;
                for (int e = 0; e < links.Length; e++) {
                    Link link = links[e];
                    if (link.Charts.x != link.Charts.y) {
                        link.Charts = new int2(math.cmin(link.Charts), math.cmax(link.Charts));
                        links[count++] = link;
                    }
                }
                links.ResizeUninitialized(count);
                links.Sort();
                int last = -1;
                for (int e = 0; e < count; e++) {
                    Link link = links[e];
                    if (last >= 0 && math.all(links[last].Charts == link.Charts)) {
                        link.Length += links[last].Length;
                        links[last] = link;
                    } else {
                        links[++last] = link;
                    }
                }
                links.ResizeUninitialized(last + 1);
                return last >= 0;
            }

            /// <summary>The mean normal of each chart and the largest angle of a face to it.</summary>
            private void FitCones(NativeArray<float3> normals, NativeArray<float4> sums, NativeArray<float4> cones, int count) {
                for (int c = 0; c < count; c++) {
                    float3 n = sums[c].xyz;
                    float length = math.length(n);
                    cones[c] = new float4(length > 0f ? n / length : n, 1f);
                }
                for (int f = 0; f < Charts.Length; f++) {
                    float4 cone = cones[Charts[f]];
                    cone.w = math.min(cone.w, math.dot(cone.xyz, normals[f]));
                    cones[Charts[f]] = cone;
                }
                for (int c = 0; c < count; c++) {
                    float4 cone = cones[c];
                    cone.w = math.acos(math.max(cone.w, -1f));
                    cones[c] = cone;
                }
            }

            private static float JoinedHalfAngle(float4 a, float4 b) {
                float angle = math.acos(math.clamp(math.dot(a.xyz, b.xyz), -1f, 1f));
                return (math.max(a.w, angle + b.w) - math.min(-a.w, angle - b.w)) * 0.5f;
            }

            /// <summary>Gives the charts that remain consecutive numbers in their order.</summary>
            private static int Renumber(NativeArray<int> map, NativeArray<float4> sums, int count) {
                int next = 0;
                for (int c = 0; c < count; c++) {
                    // A chart merges into one with a smaller number, which has its new number already.
                    if (map[c] == c) {
                        sums[next] = sums[c];
                        map[c] = next++;
                    } else {
                        map[c] = map[map[c]];
                    }
                }
                return next;
            }
        }

        /// <summary>Writes each chart as a mesh of its own, as CuMesh's <c>construct_chart_mesh</c>.</summary>
        [BurstCompile(DisableSafetyChecks = true)]
        private struct Split : IJob {
            [ReadOnly] public NativeArray<int3> Faces;
            [ReadOnly] public NativeArray<int> Charts;
            public int VertexCount;
            public ChartClustering Result;

            public void Execute() {
                // A chart takes the number of its smallest face, and the faces of a chart are connected, so the first
                // face that shows a chart gives its place.
                var order = new NativeArray<int>(Faces.Length, Allocator.Temp);
                var sizes = new NativeList<int>(Allocator.Temp);
                for (int f = 0; f < Faces.Length; f++) {
                    if (order[Charts[f]] == 0) {
                        sizes.Add(0);
                        order[Charts[f]] = sizes.Length;
                    }
                    sizes[order[Charts[f]] - 1]++;
                }
                int total = 0;
                for (int c = 0; c < sizes.Length; c++) {
                    Result.IndexOffsets.Add(3 * total);
                    total += sizes[c];
                    sizes[c] = total - sizes[c];
                }
                Result.IndexOffsets.Add(3 * total);
                var sorted = new NativeArray<int>(Faces.Length, Allocator.Temp);
                for (int f = 0; f < Faces.Length; f++) {
                    sorted[sizes[order[Charts[f]] - 1]++] = f;
                }

                Result.Indices.ResizeUninitialized(3 * total);
                var local = new NativeArray<int>(VertexCount, Allocator.Temp);
                var seen = new NativeArray<int>(VertexCount, Allocator.Temp);
                for (int c = 0; c < sizes.Length; c++) {
                    int start = Result.VertexMap.Length;
                    Result.VertexOffsets.Add(start);
                    int first = Result.IndexOffsets[c], end = Result.IndexOffsets[c + 1];
                    for (int i = first; i < end; i++) {
                        int v = Faces[sorted[i / 3]][i % 3];
                        if (seen[v] != c + 1) {
                            seen[v] = c + 1;
                            Result.VertexMap.Add(v);
                        }
                    }
                    var vertices = Result.VertexMap.AsArray().GetSubArray(start, Result.VertexMap.Length - start);
                    vertices.Sort();
                    for (int i = 0; i < vertices.Length; i++) {
                        local[vertices[i]] = i;
                    }
                    for (int i = first; i < end; i++) {
                        Result.Indices[i] = local[Faces[sorted[i / 3]][i % 3]];
                    }
                }
                Result.VertexOffsets.Add(Result.VertexMap.Length);
            }
        }
    }
}
