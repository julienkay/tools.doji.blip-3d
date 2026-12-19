using System;
using Unity.Collections;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>An indexed triangle mesh in TRELLIS's axes, in native memory for the jobs of the GLB post-process.</summary>
    internal struct TriangleMesh : IDisposable {

        public NativeList<float3> Vertices;
        public NativeList<int3> Faces;

        public TriangleMesh(Allocator allocator) {
            Vertices = new NativeList<float3>(allocator);
            Faces = new NativeList<int3>(allocator);
        }

        public void Dispose() {
            Vertices.Dispose();
            Faces.Dispose();
        }
    }
}
