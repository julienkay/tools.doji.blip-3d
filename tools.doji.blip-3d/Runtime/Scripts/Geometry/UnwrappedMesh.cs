using System;
using System.Threading.Tasks;
using Doji.XAtlas;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// A mesh in TRELLIS's axes with smooth normals and a UV atlas, as CuMesh's <c>uv_unwrap</c> makes it: one xAtlas
    /// mesh per chart of <see cref="ChartClustering"/>.
    /// </summary>
    internal struct UnwrappedMesh : IDisposable {

        public NativeList<float3> Positions;
        public NativeList<float3> Normals;

        /// <summary>The coordinates in the atlas, from 0 to 1.</summary>
        public NativeList<float2> UV;
        public NativeList<int3> Faces;

        /// <summary>Unwraps <paramref name="mesh"/>, which loses its faces without an area.</summary>
        public static async Task<UnwrappedMesh> CreateAsync(TriangleMesh mesh, Allocator allocator, JobWait wait) {
            await wait.For(new RemoveFlatFaces { Mesh = mesh }.Schedule());
            using var normals = new NativeArray<float3>(mesh.Vertices.Length, Allocator.Persistent);
            await wait.For(new SumNormals { Mesh = mesh, Normals = normals }.Schedule());
            using var charts = await ChartClustering.ComputeAsync(mesh, Allocator.Persistent, wait);
            using var positions = new NativeArray<float3>(charts.VertexMap.Length, Allocator.Persistent);
            await wait.For(new TakePositions { Source = mesh.Vertices.AsArray(), Map = charts.VertexMap.AsArray(), Positions = positions }.Schedule());

            using var atlas = new Atlas();
            for (int c = 0; c < charts.Count; c++) {
                int vertex = charts.VertexOffsets[c], index = charts.IndexOffsets[c];
                atlas.AddMesh(positions.GetSubArray(vertex, charts.VertexOffsets[c + 1] - vertex),
                    charts.Indices.AsArray().GetSubArray(index, charts.IndexOffsets[c + 1] - index));
            }
            // The atlas waits for its jobs on the main thread. Over frames, the main thread can schedule GPU work meanwhile.
            if (wait.IsBlocking) {
                atlas.ComputeCharts();
                atlas.PackCharts();
            } else {
                await atlas.ComputeChartsAsync();
                await atlas.PackChartsAsync();
            }

            var result = new UnwrappedMesh {
                Positions = new NativeList<float3>(allocator), Normals = new NativeList<float3>(allocator),
                UV = new NativeList<float2>(allocator), Faces = new NativeList<int3>(allocator)
            };
            for (int c = 0; c < charts.Count; c++) {
                int vertex = charts.VertexOffsets[c];
                using var part = atlas.GetMesh(c);
                new Append {
                    Vertices = part.Vertices, Indices = part.Indices, Source = mesh.Vertices.AsArray(), SourceNormals = normals,
                    Map = charts.VertexMap.AsArray().GetSubArray(vertex, charts.VertexOffsets[c + 1] - vertex), Result = result
                }.Run();
            }
            return result;
        }

        public void Dispose() {
            Positions.Dispose();
            Normals.Dispose();
            UV.Dispose();
            Faces.Dispose();
        }

        /// <summary>CuMesh's <c>remove_degenerate_faces</c> with its default thresholds.</summary>
        [BurstCompile]
        private struct RemoveFlatFaces : IJob {
            public TriangleMesh Mesh;

            public void Execute() {
                int count = 0;
                for (int f = 0; f < Mesh.Faces.Length; f++) {
                    int3 t = Mesh.Faces[f];
                    if (t.x == t.y || t.y == t.z || t.z == t.x) {
                        continue;
                    }
                    float3 a = Mesh.Vertices[t.x], b = Mesh.Vertices[t.y], c = Mesh.Vertices[t.z];
                    float longestSq = math.max(math.distancesq(a, b), math.max(math.distancesq(b, c), math.distancesq(c, a)));
                    float area = 0.5f * math.length(math.cross(b - a, c - b));
                    if (area >= math.min(1e-12f * longestSq, 1e-24f)) {
                        Mesh.Faces[count++] = t;
                    }
                }
                Mesh.Faces.ResizeUninitialized(count);
            }
        }

        /// <summary>The normal of each vertex: the mean of those of its faces, weighted by their area.</summary>
        [BurstCompile]
        private struct SumNormals : IJob {
            [ReadOnly] public TriangleMesh Mesh;
            public NativeArray<float3> Normals;

            public void Execute() {
                for (int f = 0; f < Mesh.Faces.Length; f++) {
                    int3 t = Mesh.Faces[f];
                    float3 a = Mesh.Vertices[t.x];
                    float3 n = math.cross(Mesh.Vertices[t.y] - a, Mesh.Vertices[t.z] - a);
                    Normals[t.x] += n;
                    Normals[t.y] += n;
                    Normals[t.z] += n;
                }
                for (int v = 0; v < Normals.Length; v++) {
                    Normals[v] = math.normalizesafe(Normals[v], new float3(0f, 0f, 1f));
                }
            }
        }

        [BurstCompile]
        private struct TakePositions : IJob {
            [ReadOnly] public NativeArray<float3> Source;
            [ReadOnly] public NativeArray<int> Map;
            [WriteOnly] public NativeArray<float3> Positions;

            public void Execute() {
                for (int i = 0; i < Map.Length; i++) {
                    Positions[i] = Source[Map[i]];
                }
            }
        }

        [BurstCompile]
        private struct Append : IJob {
            [ReadOnly] public NativeArray<AtlasVertex> Vertices;
            [ReadOnly] public NativeArray<int> Indices;
            [ReadOnly] public NativeArray<float3> Source;
            [ReadOnly] public NativeArray<float3> SourceNormals;
            [ReadOnly] public NativeArray<int> Map;
            public UnwrappedMesh Result;

            public void Execute() {
                int start = Result.Positions.Length;
                for (int i = 0; i < Vertices.Length; i++) {
                    int v = Map[Vertices[i].Xref];
                    Result.Positions.Add(Source[v]);
                    Result.Normals.Add(SourceNormals[v]);
                    Result.UV.Add(Vertices[i].UV);
                }
                for (int i = 0; i < Indices.Length; i += 3) {
                    Result.Faces.Add(start + new int3(Indices[i], Indices[i + 1], Indices[i + 2]));
                }
            }
        }
    }
}
