using System;
using System.Collections.Generic;
using System.Linq;
using NUnit.Framework;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The steps from the decoded mesh to the textured one, against the reference of tools/make_postprocess_reference.py.
    /// Each step starts from the reference of the step before it.
    /// </summary>
    public class PostProcessTest {

        private const int Resolution = 64, TargetFaces = 2000;
        private const float MaxHolePerimeter = 8 * HoleFilling.DefaultMaxPerimeter;

        [Test]
        public void HoleFilling_MatchesReference() {
            using var mesh = Load("tiny_shape_dec_mesh");
            HoleFilling.RunAsync(mesh, JobWait.Blocking, MaxHolePerimeter).GetAwaiter().GetResult();
            AssertSameMesh("postprocess_filled", mesh, 1e-6f);
        }

        [Test]
        public void Closest_MatchesSearchOverAllTriangles() {
            using var mesh = Load("postprocess_filled");
            using var bvh = SyncTask.Run(TriangleBvh.BuildAsync(mesh, Allocator.TempJob, JobWait.Blocking));
            var random = new Unity.Mathematics.Random(1);
            for (int i = 0; i < 300; i++) {
                float3 p = random.NextFloat3(-0.6f, 0.6f);
                float expected = float.MaxValue;
                foreach (int3 t in mesh.Faces) {
                    expected = math.min(expected, Distance(p, mesh.Vertices[t.x], mesh.Vertices[t.y], mesh.Vertices[t.z]));
                }
                Assert.That(bvh.Closest(p, 4f, out float distance, out float3 point), Is.True);
                Assert.That(distance, Is.EqualTo(expected).Within(1e-5f), $"point {i}");
                Assert.That(math.distance(p, point), Is.EqualTo(distance).Within(1e-5f), $"point {i}");
                Assert.That(bvh.Closest(p, 0.99f * expected, out _, out _), Is.False, $"point {i}");
            }
        }

        [Test]
        public void Remesher_MatchesReference() {
            using var mesh = Load("postprocess_filled");
            using var shell = Remesh(mesh);
            AssertSameMesh("postprocess_shell", shell, 1e-5f);
        }

        /// <summary>The shell has no border, one winding, and faces away from the mesh.</summary>
        [Test]
        public void Shell_IsClosedAndFacesOut() {
            using var mesh = Load("postprocess_filled");
            using var shell = Remesh(mesh);
            var sides = new Dictionary<(int, int), int>();
            double volume = 0;
            foreach (int3 t in shell.Faces) {
                for (int k = 0; k < 3; k++) {
                    var side = (t[k], t[(k + 1) % 3]);
                    sides[side] = sides.TryGetValue(side, out int n) ? n + 1 : 1;
                }
                volume += math.dot(shell.Vertices[t.x], math.cross(shell.Vertices[t.y], shell.Vertices[t.z])) / 6;
            }
            foreach (var (side, count) in sides) {
                Assert.That(sides.TryGetValue((side.Item2, side.Item1), out int back) ? back : 0, Is.EqualTo(count), $"edge {side}");
            }
            Assert.That(volume, Is.GreaterThan(0));
        }

        /// <summary>
        /// The costs of the reference are in double precision, so single collapses differ. The result has as many faces
        /// in about as many steps, and is as close to the shell.
        /// </summary>
        [Test]
        public void Simplifier_IsCloseToReference() {
            using var shell = Load("postprocess_shell");
            using var mesh = Load("postprocess_shell");
            using var expected = Load("postprocess_simple");
            int steps = SyncTask.Run(MeshSimplifier.RunAsync(mesh, TargetFaces, JobWait.Blocking));
            int expectedSteps = TestUtils.LoadInts("postprocess_simple_steps")[0];
            float error = LargestDistance(mesh, shell), expectedError = LargestDistance(expected, shell);
            Debug.Log($"{mesh.Faces.Length} faces in {steps} steps (reference {expected.Faces.Length} in {expectedSteps}), " +
                $"largest distance to the shell {error:G3} (reference {expectedError:G3})");
            Assert.That(mesh.Faces.Length, Is.LessThanOrEqualTo(TargetFaces));
            Assert.That(mesh.Faces.Length, Is.EqualTo(expected.Faces.Length).Within(0.05 * TargetFaces));
            Assert.That(steps, Is.EqualTo(expectedSteps).Within(2));
            Assert.That(error, Is.LessThan(1.25f * expectedError));
        }

        [Test]
        public void Simplifier_GivesTheSameMeshEachTime() {
            using var first = Load("postprocess_shell");
            using var second = Load("postprocess_shell");
            SyncTask.Run(MeshSimplifier.RunAsync(first, TargetFaces, JobWait.Blocking));
            SyncTask.Run(MeshSimplifier.RunAsync(second, TargetFaces, JobWait.Blocking));
            Assert.That(second.Vertices.AsArray().ToArray(), Is.EqualTo(first.Vertices.AsArray().ToArray()));
            Assert.That(second.Faces.AsArray().ToArray(), Is.EqualTo(first.Faces.AsArray().ToArray()));
        }

        [Test]
        public void Charts_MatchReference() {
            using var mesh = Load("postprocess_simple");
            int[] expected = TestUtils.LoadInts("postprocess_charts");
            using var charts = SyncTask.Run(ChartClustering.ComputeAsync(mesh, Allocator.TempJob, JobWait.Blocking));
            Assert.That(charts.Count, Is.EqualTo(expected.Max() + 1));
            for (int c = 0; c < charts.Count; c++) {
                int vertex = charts.VertexOffsets[c];
                var faces = new List<int3>();
                for (int i = charts.IndexOffsets[c]; i < charts.IndexOffsets[c + 1]; i += 3) {
                    faces.Add(new int3(charts.VertexMap[vertex + charts.Indices[i]], charts.VertexMap[vertex + charts.Indices[i + 1]],
                        charts.VertexMap[vertex + charts.Indices[i + 2]]));
                }
                Assert.That(faces, Is.EqualTo(Enumerable.Range(0, expected.Length).Where(f => expected[f] == c).Select(f => mesh.Faces[f])),
                    $"chart {c}");
            }
        }

        /// <summary>Each texel holds the attributes at the place of its face, for attributes that are linear in space.</summary>
        [Test]
        public void Bake_SamplesTheVoxelsAtTheSurface() {
            const int grid = 16, size = 128;
            using var mesh = Cube(0.6f);
            using var bvh = SyncTask.Run(TriangleBvh.BuildAsync(mesh, Allocator.TempJob, JobWait.Blocking));
            var coords = new List<int>();
            var features = new List<float>();
            for (int i = 0; i < grid * grid * grid; i++) {
                var cell = new int3(i / (grid * grid), i / grid % grid, i % grid);
                coords.AddRange(new[] { cell.x, cell.y, cell.z });
                float3 p = ((float3)cell + 0.5f) / grid;
                features.AddRange(new[] { p.x, p.y, p.z, 0.25f, p.x, 0.5f });
            }
            using var unwrapped = SyncTask.Run(UnwrappedMesh.CreateAsync(mesh, Allocator.TempJob, JobWait.Blocking));
            using var color = new NativeArray<Color32>(size * size, Allocator.TempJob);
            using var surface = new NativeArray<Color32>(size * size, Allocator.TempJob);
            TextureBaker.BakeAsync(unwrapped, bvh, new TextureVoxels(grid, coords.ToArray(), features.ToArray(), 6), size, color, surface, JobWait.Blocking).GetAwaiter().GetResult();
            Assert.That(unwrapped.Faces.Length, Is.EqualTo(12));
            foreach (int3 t in unwrapped.Faces) {
                float2 uv = (unwrapped.UV[t.x] + unwrapped.UV[t.y] + unwrapped.UV[t.z]) / 3f;
                var texel = (int2)(uv * size);
                float2 a = unwrapped.UV[t.x], b = unwrapped.UV[t.y], c = unwrapped.UV[t.z], s = ((float2)texel + 0.5f) / size;
                float area = Cross(b - a, c - a), u = Cross(b - s, c - s) / area, v = Cross(c - s, a - s) / area;
                float3 p = u * unwrapped.Positions[t.x] + v * unwrapped.Positions[t.y] + (1 - u - v) * unwrapped.Positions[t.z] + 0.5f;
                Color32 actual = color[texel.y * size + texel.x], other = surface[texel.y * size + texel.x];
                Assert.That(math.cmax(math.abs(new float3(actual.r, actual.g, actual.b) - 255f * p)), Is.LessThan(1.5f), $"color {actual} at {p}");
                Assert.That(actual.a, Is.EqualTo(127).Within(1), "alpha");
                Assert.That(other.g, Is.EqualTo(255 * p.x).Within(1.5), "roughness");
                Assert.That(other.b, Is.EqualTo(63).Within(1), "metallic");
            }
        }

        /// <summary>The atlas keeps every face, and no two faces cover the same place.</summary>
        [Test]
        public void Unwrap_KeepsTheFacesApart() {
            const int size = 1024;
            using var mesh = Load("postprocess_simple");
            int faces = mesh.Faces.Length;
            using var unwrapped = SyncTask.Run(UnwrappedMesh.CreateAsync(mesh, Allocator.TempJob, JobWait.Blocking));
            Assert.That(unwrapped.Faces.Length, Is.EqualTo(faces));
            var owner = new int[size * size];
            int shared = 0, covered = 0;
            for (int f = 0; f < faces; f++) {
                int3 t = unwrapped.Faces[f];
                float2 a = unwrapped.UV[t.x] * size, b = unwrapped.UV[t.y] * size, c = unwrapped.UV[t.z] * size;
                float2 low = math.min(a, math.min(b, c)), high = math.max(a, math.max(b, c));
                Assert.That(math.all(low >= 0f & high <= size), $"face {f}");
                float area = Cross(b - a, c - a);
                for (int y = (int)low.y; y < math.min(high.y, size); y++) {
                    for (int x = (int)low.x; x < math.min(high.x, size); x++) {
                        var s = new float2(x + 0.5f, y + 0.5f);
                        float u = Cross(b - s, c - s) / area, v = Cross(c - s, a - s) / area;
                        // Places on an edge belong to both of its faces.
                        if (u > 1e-3f && v > 1e-3f && u + v < 1f - 1e-3f) {
                            covered++;
                            shared += owner[y * size + x] != 0 ? 1 : 0;
                            owner[y * size + x] = f + 1;
                        }
                    }
                }
            }
            Debug.Log($"{(float)covered / owner.Length:P0} of the atlas covered, {shared} texels shared");
            Assert.That(covered, Is.GreaterThan(owner.Length / 4));
            Assert.That(shared, Is.Zero);
        }

        [Test]
        public void Inpaint_MatchesOpenCv([Values(1, 3)] int radius) {
            int[] image = TestUtils.LoadInts("postprocess_inpaint_image"), expected = TestUtils.LoadInts("postprocess_inpaint_" + radius);
            using var known = new NativeArray<bool>(TestUtils.LoadBools("postprocess_inpaint_known"), Allocator.TempJob);
            using var pixels = new NativeArray<Color32>(known.Length, Allocator.TempJob);
            var view = pixels;
            for (int i = 0; i < pixels.Length; i++) {
                view[i] = new Color32((byte)image[3 * i], (byte)image[3 * i + 1], (byte)image[3 * i + 2], 0);
            }
            new TeleaInpaint { Image = pixels, KnownPixels = known, Width = 64, Radius = radius }.Schedule().Complete();
            var actual = pixels.SelectMany(p => new int[] { p.r, p.g, p.b }).ToArray();
            int different = actual.Zip(expected, (x, y) => x != y ? 1 : 0).Sum();
            Debug.Log($"{different} of {actual.Length} values differ");
            Assert.That(actual, Is.EqualTo(expected));
        }

        /// <summary>A cube with a smaller cube inside that faces inward, and a separate cube beside them.</summary>
        [Test]
        public void InnerShellRemoval_KeepsTheOutwardParts() {
            using var mesh = Cube(2f);
            void Append(TriangleMesh part, float3 offset, bool inward) {
                int first = mesh.Vertices.Length;
                foreach (float3 v in part.Vertices) {
                    mesh.Vertices.Add(v + offset);
                }
                foreach (int3 t in part.Faces) {
                    mesh.Faces.Add(first + (inward ? t.xzy : t));
                }
            }
            using (var inner = Cube(1f)) {
                Append(inner, 0f, inward: true);
            }
            using (var beside = Cube(1f)) {
                Append(beside, new float3(3f, 0f, 0f), inward: false);
            }
            int removed = SyncTask.Run(InnerShellRemoval.RunAsync(mesh, JobWait.Blocking));
            Assert.That(removed, Is.EqualTo(12));
            Assert.That(mesh.Vertices.Length, Is.EqualTo(16));
            Assert.That(mesh.Faces.Length, Is.EqualTo(24));
            Assert.That(mesh.Vertices[8], Is.EqualTo(new float3(2.5f, -0.5f, -0.5f)));
            Assert.That(mesh.Faces.AsArray().ToArray().Max(t => math.cmax(t)), Is.EqualTo(15));
        }

        private static TriangleMesh Remesh(TriangleMesh mesh) {
            using var bvh = SyncTask.Run(TriangleBvh.BuildAsync(mesh, Allocator.TempJob, JobWait.Blocking));
            return SyncTask.Run(NarrowBandRemesher.RunAsync(bvh, Resolution, (Resolution + 3) / (double)Resolution, 1, Allocator.TempJob, JobWait.Blocking));
        }

        private static TriangleMesh Load(string name) {
            var mesh = new TriangleMesh(Allocator.TempJob);
            float[] v = TestUtils.LoadFromFile(name + "_vertices");
            int[] f = TestUtils.LoadInts(name + "_faces");
            for (int i = 0; i < v.Length; i += 3) {
                mesh.Vertices.Add(new float3(v[i], v[i + 1], v[i + 2]));
            }
            for (int i = 0; i < f.Length; i += 3) {
                mesh.Faces.Add(new int3(f[i], f[i + 1], f[i + 2]));
            }
            return mesh;
        }

        /// <summary>A cube around the origin, facing out.</summary>
        private static TriangleMesh Cube(float side) {
            var mesh = new TriangleMesh(Allocator.TempJob);
            for (int i = 0; i < 8; i++) {
                mesh.Vertices.Add((new float3(i & 1, i >> 1 & 1, i >> 2) - 0.5f) * side);
            }
            foreach (int4 q in new[] { new int4(0, 2, 3, 1), new int4(4, 5, 7, 6), new int4(0, 1, 5, 4), new int4(2, 6, 7, 3), new int4(0, 4, 6, 2), new int4(1, 3, 7, 5) }) {
                mesh.Faces.Add(q.xyz);
                mesh.Faces.Add(q.xzw);
            }
            return mesh;
        }

        /// <summary>The vertices match in order, and the faces as a set in which each starts at its smallest vertex.</summary>
        private static void AssertSameMesh(string name, TriangleMesh mesh, float tolerance) {
            TestUtils.AssertClose(TestUtils.LoadFromFile(name + "_vertices"), mesh.Vertices.AsArray().Reinterpret<float>(12).ToArray(), tolerance, name);
            var faces = mesh.Faces.AsArray().ToArray().Select(t => t.x < t.y && t.x < t.z ? t : t.y < t.z ? t.yzx : t.zxy)
                .OrderBy(t => t.x).ThenBy(t => t.y).ThenBy(t => t.z).SelectMany(t => new[] { t.x, t.y, t.z }).ToArray();
            Assert.That(faces, Is.EqualTo(TestUtils.LoadInts(name + "_faces")), $"{name}: faces");
        }

        private static float LargestDistance(TriangleMesh from, TriangleMesh to) {
            using var bvh = SyncTask.Run(TriangleBvh.BuildAsync(to, Allocator.TempJob, JobWait.Blocking));
            float largest = 0f;
            foreach (float3 v in from.Vertices) {
                bvh.Closest(v, 4f, out float distance, out _);
                largest = math.max(largest, distance);
            }
            return largest;
        }

        private static float Distance(float3 p, float3 a, float3 b, float3 c) {
            float3 n = math.cross(b - a, c - a);
            if (math.lengthsq(n) > 0f && math.dot(math.cross(b - a, p - a), n) >= 0f && math.dot(math.cross(c - b, p - b), n) >= 0f &&
                math.dot(math.cross(a - c, p - c), n) >= 0f) {
                return math.abs(math.dot(p - a, math.normalize(n)));
            }
            return math.min(Distance(p, a, b), math.min(Distance(p, b, c), Distance(p, c, a)));
        }

        private static float Distance(float3 p, float3 a, float3 b) {
            float t = math.saturate(math.dot(p - a, b - a) / math.max(math.distancesq(a, b), 1e-30f));
            return math.distance(p, math.lerp(a, b, t));
        }

        private static float Cross(float2 a, float2 b) => a.x * b.y - a.y * b.x;
    }
}
