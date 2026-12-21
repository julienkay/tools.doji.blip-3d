using System;
using System.Threading.Tasks;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The unique edges of a <see cref="TriangleMesh"/> and the faces around each vertex, as CuMesh's
    /// <c>get_vertex_face_adjacency</c> and <c>get_edges</c> give them.
    /// </summary>
    /// <remarks>
    /// Edges are (smaller vertex, larger vertex) in ascending order, which is the order of CuMesh's sorted keys. The
    /// faces of a vertex are in ascending order. <see cref="BuildAsync"/> can run again after the mesh changed and reuses
    /// the memory.
    /// </remarks>
    internal struct MeshEdges : IDisposable {

        /// <summary>The start of the faces of each vertex in <see cref="VertexFaces"/>, then their total.</summary>
        public NativeList<int> FaceOffsets;
        public NativeList<int> VertexFaces;
        public NativeList<int2> Edges;

        /// <summary>The number of faces on each edge.</summary>
        public NativeList<int> FaceCounts;

        private NativeList<int> _edgeOffsets;

        /// <summary>The start of the edges of each vertex in <see cref="Edges"/>, then their total.</summary>
        public readonly NativeList<int> EdgeOffsets => _edgeOffsets;
        private NativeList<int2> _neighbors;

        public MeshEdges(Allocator allocator) {
            FaceOffsets = new NativeList<int>(allocator);
            VertexFaces = new NativeList<int>(allocator);
            Edges = new NativeList<int2>(allocator);
            FaceCounts = new NativeList<int>(allocator);
            _edgeOffsets = new NativeList<int>(allocator);
            _neighbors = new NativeList<int2>(allocator);
        }

        public async Task BuildAsync(TriangleMesh mesh, JobWait wait) {
            int vertices = mesh.Vertices.Length, faces = mesh.Faces.Length;
            FaceOffsets.ResizeUninitialized(vertices + 1);
            VertexFaces.ResizeUninitialized(3 * faces);
            _edgeOffsets.ResizeUninitialized(vertices + 1);
            _neighbors.ResizeUninitialized(6 * faces);
            await wait.For(new GroupFaces {
                Faces = mesh.Faces.AsArray(), Offsets = FaceOffsets.AsArray(), VertexFaces = VertexFaces.AsArray()
            }.Schedule());
            await wait.For(new GatherNeighbors {
                Faces = mesh.Faces.AsArray(), Offsets = FaceOffsets.AsArray(), VertexFaces = VertexFaces.AsArray(),
                Neighbors = _neighbors.AsArray(), Counts = _edgeOffsets.AsArray()
            }.Schedule(vertices, 1024));
            await wait.For(new SumCounts { Offsets = _edgeOffsets.AsArray() }.Schedule());
            int edges = _edgeOffsets[vertices];
            Edges.ResizeUninitialized(edges);
            FaceCounts.ResizeUninitialized(edges);
            await wait.For(new WriteEdges {
                FaceOffsets = FaceOffsets.AsArray(), EdgeOffsets = _edgeOffsets.AsArray(), Neighbors = _neighbors.AsArray(),
                Edges = Edges.AsArray(), FaceCounts = FaceCounts.AsArray()
            }.Schedule(vertices, 1024));
        }

        public void Dispose() {
            FaceOffsets.Dispose();
            VertexFaces.Dispose();
            Edges.Dispose();
            FaceCounts.Dispose();
            _edgeOffsets.Dispose();
            _neighbors.Dispose();
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct GroupFaces : IJob {
            [ReadOnly] public NativeArray<int3> Faces;
            public NativeArray<int> Offsets;
            public NativeArray<int> VertexFaces;

            public void Execute() {
                for (int i = 0; i < Offsets.Length; i++) {
                    Offsets[i] = 0;
                }
                for (int f = 0; f < Faces.Length; f++) {
                    int3 t = Faces[f];
                    Offsets[t.x]++;
                    Offsets[t.y]++;
                    Offsets[t.z]++;
                }
                int sum = 0;
                for (int i = 0; i < Offsets.Length; i++) {
                    sum += Offsets[i];
                    Offsets[i] = sum;
                }
                // Filling from the back leaves each offset at the start of its faces, in ascending order.
                for (int f = Faces.Length - 1; f >= 0; f--) {
                    int3 t = Faces[f];
                    VertexFaces[--Offsets[t.z]] = f;
                    VertexFaces[--Offsets[t.y]] = f;
                    VertexFaces[--Offsets[t.x]] = f;
                }
            }
        }

        /// <summary>The larger neighbors of each vertex in ascending order, with the number of faces on the edge.</summary>
        [BurstCompile(DisableSafetyChecks = true)]
        private struct GatherNeighbors : IJobParallelFor {
            [ReadOnly] public NativeArray<int3> Faces;
            [ReadOnly] public NativeArray<int> Offsets;
            [ReadOnly] public NativeArray<int> VertexFaces;
            [NativeDisableParallelForRestriction] public NativeArray<int2> Neighbors;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<int> Counts;

            public void Execute(int v) {
                int start = 2 * Offsets[v], count = 0;
                for (int i = Offsets[v]; i < Offsets[v + 1]; i++) {
                    int3 t = Faces[VertexFaces[i]];
                    for (int k = 0; k < 3; k++) {
                        if (t[k] > v) {
                            count = Insert(start, count, t[k]);
                        }
                    }
                }
                Counts[v] = count;
            }

            private int Insert(int start, int count, int vertex) {
                int at = start + count;
                while (at > start && Neighbors[at - 1].x >= vertex) {
                    at--;
                }
                if (at < start + count && Neighbors[at].x == vertex) {
                    Neighbors[at] += new int2(0, 1);
                    return count;
                }
                for (int i = start + count; i > at; i--) {
                    Neighbors[i] = Neighbors[i - 1];
                }
                Neighbors[at] = new int2(vertex, 1);
                return count + 1;
            }
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct SumCounts : IJob {
            public NativeArray<int> Offsets;

            public void Execute() {
                int sum = 0;
                for (int i = 0; i < Offsets.Length - 1; i++) {
                    int count = Offsets[i];
                    Offsets[i] = sum;
                    sum += count;
                }
                Offsets[Offsets.Length - 1] = sum;
            }
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct WriteEdges : IJobParallelFor {
            [ReadOnly] public NativeArray<int> FaceOffsets;
            [ReadOnly] public NativeArray<int> EdgeOffsets;
            [ReadOnly] public NativeArray<int2> Neighbors;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<int2> Edges;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<int> FaceCounts;

            public void Execute(int v) {
                int start = 2 * FaceOffsets[v] - EdgeOffsets[v];
                for (int i = EdgeOffsets[v]; i < EdgeOffsets[v + 1]; i++) {
                    int2 neighbor = Neighbors[start + i];
                    Edges[i] = new int2(v, neighbor.x);
                    FaceCounts[i] = neighbor.y;
                }
            }
        }
    }
}
