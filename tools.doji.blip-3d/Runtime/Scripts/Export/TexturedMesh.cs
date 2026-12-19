using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Rendering;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The final mesh of a generation with its PBR textures, made from the decoded voxels as blip3d's
    /// <c>export_glb</c> does.
    /// </summary>
    /// <remarks>
    /// The mesh is in Unity's axes (see <see cref="Axes"/>) and has UV coordinates and smooth normals. Its first
    /// submesh is opaque and its second transparent, each only if it has faces. Dispose the object to destroy the mesh
    /// and the textures.
    /// </remarks>
    public sealed class TexturedMesh : IDisposable {

        private const int TransparentAlpha = 200;
        private const int MinTransparentFaces = 64;
        private const double MinTransparentFraction = 0.003;

        public Mesh Mesh { get; private set; }

        /// <summary>Base color with alpha, in sRGB.</summary>
        public Texture2D BaseColor { get; private set; }

        /// <summary>Roughness in the green channel and metallic in the blue one, as glTF has them, in linear values.</summary>
        public Texture2D MetallicRoughness { get; private set; }

        /// <summary>Whether the mesh has an opaque submesh, which is then the first one.</summary>
        public bool HasOpaqueFaces { get; private set; }

        /// <summary>Whether the mesh has a transparent submesh, which is then the last one.</summary>
        public bool HasTransparentFaces { get; private set; }

        private TexturedMesh() { }

        /// <summary>
        /// Makes the textured mesh of the voxels of a <see cref="ShapeDecoder"/> and a <see cref="TextureDecoder"/>.
        /// </summary>
        /// <remarks>
        /// The steps are those of TRELLIS.2's <c>to_glb</c> with remeshing: fill small holes, wrap the mesh in a closed
        /// shell, simplify it, unwrap it and bake the voxels into textures. The work runs in jobs. The main thread
        /// waits for each step and continues with the next one in a later frame.
        /// </remarks>
        /// <param name="shape">The voxels of the shape.</param>
        /// <param name="texture">The attributes of the same voxels.</param>
        /// <param name="targetFaces">The largest number of triangles.</param>
        /// <param name="textureSize">The side of the textures in texels.</param>
        public static async Task<TexturedMesh> CreateAsync(ShapeVoxels shape, TextureVoxels texture, int targetFaces = 200_000,
            int textureSize = 2048) {
            if (texture.Count != shape.Count) {
                throw new ArgumentException($"The texture voxels ({texture.Count}) are not those of the shape ({shape.Count}).", nameof(texture));
            }
            using var steps = new Steps();
            steps.Extract(shape);
            await Task.Yield();
            steps.Remesh(shape.Resolution);
            await Task.Yield();
            steps.Simplify(targetFaces);
            await Task.Yield();
            steps.Unwrap();
            await Task.Yield();
            return steps.Bake(texture, textureSize);
        }

        public void Dispose() {
            UnityEngine.Object.DestroyImmediate(Mesh);
            UnityEngine.Object.DestroyImmediate(BaseColor);
            UnityEngine.Object.DestroyImmediate(MetallicRoughness);
        }

        /// <summary>The steps of <see cref="CreateAsync"/> and the native memory between them.</summary>
        internal sealed class Steps : IDisposable {

            /// <summary>The decoded mesh with its small holes filled.</summary>
            public TriangleMesh Surface;

            /// <summary>The shell around the surface, then its simplified form.</summary>
            public TriangleMesh Shell;
            public UnwrappedMesh Unwrapped;
            private TriangleBvh _bvh;
            private readonly Stack<IDisposable> _owned = new();

            public void Extract(ShapeVoxels shape) {
                Surface = Own(FlexibleDualGrid.Extract(shape, Allocator.Persistent));
                // blip3d fills the holes after decoding and to_glb does it again. The second pass closes holes that
                // touched another hole at a vertex.
                HoleFilling.Run(Surface);
                HoleFilling.Run(Surface);
                _bvh = Own(TriangleBvh.Build(Surface, Allocator.Persistent));
            }

            public void Remesh(int resolution) {
                const double band = 1;
                Shell = Own(NarrowBandRemesher.Run(_bvh, resolution, (resolution + 3 * band) / resolution, band, Allocator.Persistent));
            }

            public int Simplify(int targetFaces) => MeshSimplifier.Run(Shell, targetFaces);

            public void Unwrap() => Unwrapped = Own(UnwrappedMesh.Create(Shell, Allocator.Persistent));

            public TexturedMesh Bake(TextureVoxels voxels, int size) {
                var result = new TexturedMesh {
                    BaseColor = new Texture2D(size, size, TextureFormat.RGBA32, mipChain: true, linear: false) { name = "BaseColor" },
                    MetallicRoughness = new Texture2D(size, size, TextureFormat.RGBA32, mipChain: true, linear: true) { name = "MetallicRoughness" },
                };
                var color = result.BaseColor.GetPixelData<Color32>(0);
                TextureBaker.Bake(Unwrapped, _bvh, voxels, size, color, result.MetallicRoughness.GetPixelData<Color32>(0));
                result.BuildMesh(Unwrapped, color, size);
                result.BaseColor.Apply();
                result.MetallicRoughness.Apply();
                return result;
            }

            private T Own<T>(T value) where T : struct, IDisposable {
                _owned.Push(value);
                return value;
            }

            public void Dispose() {
                while (_owned.Count > 0) {
                    _owned.Pop().Dispose();
                }
            }
        }

        private void BuildMesh(UnwrappedMesh source, NativeArray<Color32> color, int size) {
            using var transparent = new NativeList<int>(Allocator.TempJob);
            using var opaque = new NativeList<int>(Allocator.TempJob);
            using var positions = new NativeArray<float3>(source.Positions.AsArray(), Allocator.TempJob);
            using var normals = new NativeArray<float3>(source.Normals.AsArray(), Allocator.TempJob);
            new Finish {
                Faces = source.Faces.AsArray(), UV = source.UV.AsArray(), Color = color, Size = size, Opaque = opaque,
                Transparent = transparent, Positions = positions, Normals = normals
            }.Schedule().Complete();

            HasOpaqueFaces = opaque.Length > 0;
            HasTransparentFaces = transparent.Length > 0;
            Mesh = new Mesh {
                name = "BLIP-3D", indexFormat = positions.Length > 65535 ? IndexFormat.UInt32 : IndexFormat.UInt16
            };
            Mesh.SetVertices(positions);
            Mesh.SetNormals(normals);
            Mesh.SetUVs(0, source.UV.AsArray());
            Mesh.subMeshCount = (HasOpaqueFaces ? 1 : 0) + (HasTransparentFaces ? 1 : 0);
            int submesh = 0;
            if (HasOpaqueFaces) {
                Mesh.SetIndices(opaque.AsArray(), MeshTopology.Triangles, submesh++, calculateBounds: false);
            }
            if (HasTransparentFaces) {
                Mesh.SetIndices(transparent.AsArray(), MeshTopology.Triangles, submesh, calculateBounds: false);
            }
            Mesh.RecalculateBounds();
        }

        /// <summary>Turns the mesh to Unity's axes and splits its faces as blip3d's <c>_export_glb_split</c>.</summary>
        /// <remarks>
        /// A face is transparent if the mean alpha at its corners and its center is below 200. With few transparent
        /// faces (fewer than 64, or than 0.3 % of the faces) the whole mesh is opaque.
        /// </remarks>
        [BurstCompile]
        private struct Finish : IJob {
            [ReadOnly] public NativeArray<int3> Faces;
            [ReadOnly] public NativeArray<float2> UV;
            [ReadOnly] public NativeArray<Color32> Color;
            public int Size;
            public NativeList<int> Opaque;
            public NativeList<int> Transparent;
            public NativeArray<float3> Positions;
            public NativeArray<float3> Normals;

            public void Execute() {
                for (int v = 0; v < Positions.Length; v++) {
                    Positions[v] = Turn(Positions[v]);
                    Normals[v] = Turn(Normals[v]);
                }
                var clear = new NativeArray<bool>(Faces.Length, Allocator.Temp);
                int count = 0;
                for (int f = 0; f < Faces.Length; f++) {
                    float2 a = UV[Faces[f].x], b = UV[Faces[f].y], c = UV[Faces[f].z];
                    int alpha = Alpha(a) + Alpha(b) + Alpha(c) + Alpha((a + b + c) / 3f);
                    clear[f] = alpha < 4 * TransparentAlpha;
                    count += clear[f] ? 1 : 0;
                }
                bool split = count >= math.max(MinTransparentFaces, (int)(MinTransparentFraction * Faces.Length));
                for (int f = 0; f < Faces.Length; f++) {
                    var list = split && clear[f] ? Transparent : Opaque;
                    // The axes of Unity mirror TRELLIS's, so the corners go in reverse to keep the outward side.
                    list.Add(Faces[f].x);
                    list.Add(Faces[f].z);
                    list.Add(Faces[f].y);
                }
            }

            private static float3 Turn(float3 v) => new float3(-v.x, v.z, -v.y);

            private int Alpha(float2 uv) {
                var texel = (int2)math.clamp(math.frac(uv) * (Size - 1), 0f, Size - 1);
                return Color[texel.y * Size + texel.x].a;
            }
        }
    }
}
