using System.Threading.Tasks;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Removes the parts of a closed shell that face inward. The narrow-band remesh makes such a part inside every solid
    /// region that is thicker than its band, and no view from outside reaches it.
    /// </summary>
    /// <remarks>
    /// <para>
    /// TRELLIS.2 keeps these parts. They take about a quarter of the faces of a typical shell, so the simplifier and the
    /// texture atlas spend that share on surfaces that nobody sees.
    /// </para>
    /// <para>
    /// A part is a set of faces that share vertices. It faces inward if its signed volume is negative. The faces and
    /// vertices that remain keep their order. A shell without a part of positive volume stays as it is.
    /// </para>
    /// </remarks>
    internal static class InnerShellRemoval {

        /// <returns>The number of removed faces.</returns>
        public static async Task<int> RunAsync(TriangleMesh mesh, JobWait wait) {
            using var removed = new NativeReference<int>(Allocator.Persistent);
            await wait.For(new Remove { Mesh = mesh, Removed = removed }.Schedule());
            return removed.Value;
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct Remove : IJob {
            public TriangleMesh Mesh;
            public NativeReference<int> Removed;

            public void Execute() {
                int vertexCount = Mesh.Vertices.Length;
                var parent = new NativeArray<int>(vertexCount, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                for (int v = 0; v < vertexCount; v++) {
                    parent[v] = v;
                }
                foreach (int3 t in Mesh.Faces) {
                    Union(parent, t.x, t.y);
                    Union(parent, t.x, t.z);
                }
                var volume = new NativeArray<double>(vertexCount, Allocator.Temp);
                foreach (int3 t in Mesh.Faces) {
                    double3 a = Mesh.Vertices[t.x], b = Mesh.Vertices[t.y], c = Mesh.Vertices[t.z];
                    volume[Find(parent, t.x)] += math.dot(a, math.cross(b, c));
                }
                bool outward = false;
                for (int v = 0; v < vertexCount; v++) {
                    outward |= volume[v] > 0;
                }
                if (!outward) {
                    return;
                }

                var index = new NativeArray<int>(vertexCount, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                int vertices = 0;
                for (int v = 0; v < vertexCount; v++) {
                    bool keep = volume[Find(parent, v)] >= 0;
                    index[v] = keep ? vertices : -1;
                    if (keep) {
                        Mesh.Vertices[vertices++] = Mesh.Vertices[v];
                    }
                }
                int faces = 0;
                foreach (int3 t in Mesh.Faces) {
                    if (index[t.x] >= 0) {
                        Mesh.Faces[faces++] = new int3(index[t.x], index[t.y], index[t.z]);
                    }
                }
                Removed.Value = Mesh.Faces.Length - faces;
                Mesh.Vertices.ResizeUninitialized(vertices);
                Mesh.Faces.ResizeUninitialized(faces);
            }

            private static int Find(NativeArray<int> parent, int v) {
                while (parent[v] != v) {
                    parent[v] = parent[parent[v]];
                    v = parent[v];
                }
                return v;
            }

            private static void Union(NativeArray<int> parent, int a, int b) {
                a = Find(parent, a);
                b = Find(parent, b);
                if (a != b) {
                    // The lower root wins, so the result does not depend on the order of the unions.
                    parent[math.max(a, b)] = math.min(a, b);
                }
            }
        }
    }
}
