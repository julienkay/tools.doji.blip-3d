using System.Threading.Tasks;
using Unity.Burst;
using Unity.Collections;
using Unity.Collections.LowLevel.Unsafe;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Writes the PBR attributes of the decoded voxels to textures on the UV atlas of an <see cref="UnwrappedMesh"/>, as
    /// the attribute sampling of TRELLIS.2's <c>to_glb</c>.
    /// </summary>
    /// <remarks>
    /// The position of each covered texel moves to the closest point of the decoded mesh, which corrects the shift of
    /// the shell and the simplification. The attributes there are a trilinear blend of the voxels around it, with the
    /// weights scaled to the voxels that exist. <see cref="TeleaInpaint"/> then fills the texels that no face covers.
    /// Texel row 0 is at v = 0, as in a Unity texture.
    /// </remarks>
    internal static class TextureBaker {

        private const int BandRows = 32;
        private const int ColorFillRadius = 3;
        private const int OtherFillRadius = 1;

        /// <summary>The first search radius for the closest point of the surface, in voxels.</summary>
        private const float NearLimit = 2f;

        /// <summary>Bakes the textures of <paramref name="mesh"/>, both <paramref name="size"/>² texels.</summary>
        /// <param name="mesh">The mesh to texture.</param>
        /// <param name="surface">The decoded mesh, in the box [-0.5, 0.5]³.</param>
        /// <param name="voxels">The attributes of the voxels.</param>
        /// <param name="size">The side of the textures in texels.</param>
        /// <param name="color">Base color and alpha.</param>
        /// <param name="metallicRoughness">Roughness in green and metallic in blue, as glTF expects them.</param>
        /// <param name="wait">How to wait for the jobs.</param>
        public static async Task BakeAsync(UnwrappedMesh mesh, TriangleBvh surface, TextureVoxels voxels, int size,
            NativeArray<Color32> color, NativeArray<Color32> metallicRoughness, JobWait wait) {
            using var covered = new NativeArray<bool>(size * size, Allocator.Persistent);
            using var coords = new NativeArray<int>(voxels.Coords, Allocator.Persistent);
            using var features = new NativeArray<float>(voxels.Features, Allocator.Persistent);
            using var map = new BrickMap(voxels.Resolution, Allocator.Persistent);
            await wait.For(new FillMap { Coords = coords, Map = map }.Schedule());
            // Until the last job, the second texture holds metallic, roughness and alpha.
            await wait.For(new BakeBand {
                Positions = mesh.Positions.AsArray(), UV = mesh.UV.AsArray(), Faces = mesh.Faces.AsArray(), Surface = surface,
                Map = map, Features = features, Channels = voxels.Channels, Resolution = voxels.Resolution, Size = size,
                Color = color, Other = metallicRoughness, Covered = covered
            }.Schedule((size + BandRows - 1) / BandRows, 1));
            var fillColor = new TeleaInpaint { Image = color, KnownPixels = covered, Width = size, Radius = ColorFillRadius }.Schedule();
            var fillOther = new TeleaInpaint { Image = metallicRoughness, KnownPixels = covered, Width = size, Radius = OtherFillRadius }.Schedule();
            await wait.For(JobHandle.CombineDependencies(fillColor, fillOther));
            await wait.For(new Arrange { Color = color, Other = metallicRoughness }.Schedule(size * size, 4096));
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct FillMap : IJob {
            [ReadOnly] public NativeArray<int> Coords;
            public BrickMap Map;

            public void Execute() {
                for (int i = 0; i < Coords.Length / 3; i++) {
                    Map.TryAdd(new int3(Coords[3 * i], Coords[3 * i + 1], Coords[3 * i + 2]), i);
                }
            }
        }

        /// <summary>
        /// Rasterizes the faces in UV space and samples the attributes of each covered texel, for one band of rows.
        /// </summary>
        /// <remarks>
        /// As nvdiffrast: corners snap to 1/16 texel, a texel is covered if its center is inside the face or on its top
        /// or left edge, and the weights of the corners come from the exact coordinates.
        /// </remarks>
        [BurstCompile(DisableSafetyChecks = true)]
        private struct BakeBand : IJobParallelFor {
            [ReadOnly] public NativeArray<float3> Positions;
            [ReadOnly] public NativeArray<float2> UV;
            [ReadOnly] public NativeArray<int3> Faces;
            [ReadOnly] public TriangleBvh Surface;
            [ReadOnly] public BrickMap Map;
            [ReadOnly] public NativeArray<float> Features;
            public int Channels, Resolution, Size;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<Color32> Color;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<Color32> Other;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<bool> Covered;

            public void Execute(int band) {
                int firstRow = band * BandRows, rows = math.min(BandRows, Size - firstRow);
                var positions = new NativeArray<float4>(rows * Size, Allocator.Temp);
                for (int f = 0; f < Faces.Length; f++) {
                    int3 t = Faces[f];
                    float2 a = UV[t.x] * Size, b = UV[t.y] * Size, c = UV[t.z] * Size;
                    float low = math.min(a.y, math.min(b.y, c.y)), high = math.max(a.y, math.max(b.y, c.y));
                    if (high >= firstRow - 1 && low <= firstRow + rows + 1) {
                        Draw(positions, firstRow, rows, t, a, b, c);
                    }
                }
                for (int i = 0; i < positions.Length; i++) {
                    bool covered = positions[i].w > 0f;
                    Covered[firstRow * Size + i] = covered;
                    if (covered) {
                        // Almost every texel is within a few voxels of the surface, and a small limit prunes the search
                        // early. A point found within the limit is the closest of all, so the result is the same.
                        if (!Surface.Closest(positions[i].xyz, NearLimit / Resolution, out _, out float3 point)) {
                            Surface.Closest(positions[i].xyz, 4f, out _, out point);
                        }
                        Sample((point + 0.5f) * Resolution, out float3 color, out float3 other);
                        Color[firstRow * Size + i] = ToBytes(color);
                        Other[firstRow * Size + i] = ToBytes(other);
                    } else {
                        Color[firstRow * Size + i] = default;
                        Other[firstRow * Size + i] = default;
                    }
                }
            }

            private void Draw(NativeArray<float4> positions, int firstRow, int rows, int3 t, float2 a, float2 b, float2 c) {
                float area = Cross(b - a, c - a);
                int2 p = (int2)math.round(a * 16f), q = (int2)math.round(b * 16f), r = (int2)math.round(c * 16f);
                long orientation = Cross(q - p, r - p);
                if (orientation == 0 || area == 0f) {
                    return;
                }
                if (orientation < 0) {
                    (q, r) = (r, q);
                }
                int2 low = math.min(p, math.min(q, r)), high = math.max(p, math.max(q, r));
                int x0 = math.max((low.x - 8 + 15) >> 4, 0), x1 = math.min((high.x - 8) >> 4, Size - 1);
                int y0 = math.max((low.y - 8 + 15) >> 4, firstRow), y1 = math.min((high.y - 8) >> 4, firstRow + rows - 1);
                for (int y = y0; y <= y1; y++) {
                    for (int x = x0; x <= x1; x++) {
                        var center = new int2(16 * x + 8, 16 * y + 8);
                        if (!Inside(p, q, center) || !Inside(q, r, center) || !Inside(r, p, center)) {
                            continue;
                        }
                        float2 s = new float2(x + 0.5f, y + 0.5f);
                        float u = math.saturate(Cross(b - s, c - s) / area), v = math.saturate(Cross(c - s, a - s) / area);
                        float sum = math.max(u + v, 1f);
                        u /= sum;
                        v /= sum;
                        positions[(y - firstRow) * Size + x] = new float4(
                            Positions[t.x] * u + Positions[t.y] * v + Positions[t.z] * (1f - u - v), 1f);
                    }
                }
            }

            /// <summary>Whether a texel center is left of an edge. A center on the edge belongs to one of its two faces.</summary>
            private static bool Inside(int2 from, int2 to, int2 center) {
                int2 edge = to - from;
                long side = Cross(edge, center - from);
                return side > 0 || (side == 0 && (edge.y < 0 || (edge.y == 0 && edge.x > 0)));
            }

            private static long Cross(int2 a, int2 b) => (long)a.x * b.y - (long)a.y * b.x;

            private static float Cross(float2 a, float2 b) => a.x * b.y - a.y * b.x;

            /// <summary>flex_gemm's <c>grid_sample_3d</c> in trilinear mode. Voxel centers are at half coordinates.</summary>
            private void Sample(float3 p, out float3 color, out float3 other) {
                var corner = (int3)math.floor(p - 0.5f);
                color = 0f;
                other = 0f;
                float total = 0f;
                for (int k = 0; k < 8; k++) {
                    int3 cell = corner + new int3(k & 1, k >> 1 & 1, k >> 2);
                    int voxel = Map.Find(cell);
                    if (voxel < 0) {
                        continue;
                    }
                    float3 near = 1f - math.abs(p - cell - 0.5f);
                    float weight = near.x * near.y * near.z;
                    int row = voxel * Channels;
                    color += weight * new float3(Features[row], Features[row + 1], Features[row + 2]);
                    other += weight * new float3(Features[row + 3], Features[row + 4], Features[row + 5]);
                    total += weight;
                }
                total = math.max(total, 1e-12f);
                color /= total;
                other /= total;
            }

            private static Color32 ToBytes(float3 value) {
                var bytes = (int3)math.clamp(value * 255f, 0f, 255f);
                return new Color32((byte)bytes.x, (byte)bytes.y, (byte)bytes.z, 0);
            }
        }

        [BurstCompile(DisableSafetyChecks = true)]
        private struct Arrange : IJobParallelFor {
            public NativeArray<Color32> Color;
            public NativeArray<Color32> Other;

            public void Execute(int i) {
                Color32 color = Color[i], other = Other[i];
                Color[i] = new Color32(color.r, color.g, color.b, other.b);
                Other[i] = new Color32(0, other.g, other.r, 255);
            }
        }
    }
}
