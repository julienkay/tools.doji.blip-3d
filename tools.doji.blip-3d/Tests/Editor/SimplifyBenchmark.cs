using System;
using System.Collections;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Linq;
using NUnit.Framework;
using Unity.Collections;
using Unity.Mathematics;
using UnityEngine.TestTools;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// Times <see cref="MeshSimplifier"/> alone on the remeshed shell of the typewriter picture, so a change to the
    /// simplifier takes one short run. The first run makes the shell from the cached voxels of <see cref="RealImageTest"/>
    /// and saves it to .cache/real.
    /// </summary>
    /// <remarks>
    /// <c>BLIP_REPS</c> sets the number of runs (default 3). Every run must give <see cref="ExpectedHash"/>, the output of
    /// the simplifier before its shortcuts. Run with <c>--burst-force-sync-compilation</c>, and delete
    /// <c>Library/BurstCache</c> after changing the fields of a job: Burst can run the old code with the new fields.
    /// </remarks>
    [Explicit("Profiling: needs the cached voxels of RealImageTest.")]
    public class SimplifyBenchmark {

        private const int TargetFaces = 200_000;

        /// <summary>The hash of the simplified shell, the same as with the cost of every edge computed in every step.</summary>
        private const ulong ExpectedHash = 0x869D85E76842A9FB;

        private static string ShellPath => Path.Combine(CacheFiles.Root, "real", "outer_shell_typewriter.bin");
        private static string SimplifiedPath => Path.Combine(CacheFiles.Root, "real", "outer_simplified_typewriter.bin");

        [UnityTest, Timeout(1800000)]
        public IEnumerator Simplify_GivesTheSameMesh() {
            if (!File.Exists(ShellPath)) {
                MakeShell();
            }
            var (vertices, faces) = LoadShell();
            int reps = int.Parse(Environment.GetEnvironmentVariable("BLIP_REPS") ?? "3");
            Debug.Log($"BENCH shell of {vertices.Length} vertices, {faces.Length} faces");
            var times = new List<double>();
            try {
                for (int rep = 0; rep < reps; rep++) {
                    var mesh = new TriangleMesh(Allocator.Persistent);
                    try {
                        mesh.Vertices.AddRange(vertices);
                        mesh.Faces.AddRange(faces);
                        var watch = Stopwatch.StartNew();
                        int steps = SyncTask.Run(MeshSimplifier.RunAsync(mesh, TargetFaces, JobWait.Blocking));
                        double ms = watch.Elapsed.TotalMilliseconds;
                        ulong hash = Hash(mesh);
                        times.Add(ms);
                        Debug.Log($"BENCH run {rep}: {ms:F0} ms, {steps} steps, {mesh.Faces.Length} faces, hash {hash:X16}");
                        Assert.That(hash, Is.EqualTo(ExpectedHash), "The simplified mesh changed.");
                        if (!File.Exists(SimplifiedPath)) {
                            Save(SimplifiedPath, mesh);
                        }
                    } finally {
                        mesh.Dispose();
                    }
                    yield return null;
                }
            } finally {
                vertices.Dispose();
                faces.Dispose();
            }
            Debug.Log($"BENCH median {times.OrderBy(t => t).ElementAt(times.Count / 2):F0} ms");
        }

        /// <summary>Times <see cref="UnwrappedMesh.CreateAsync"/> on the simplified shell that <see cref="Simplify_GivesTheSameMesh"/> saves.</summary>
        [UnityTest, Timeout(1800000)]
        public IEnumerator Unwrap_EachPart() {
            if (!File.Exists(SimplifiedPath)) {
                Assert.Ignore("Run Simplify_GivesTheSameMesh first.");
            }
            int reps = int.Parse(Environment.GetEnvironmentVariable("BLIP_REPS") ?? "3");
            for (int rep = 0; rep < reps; rep++) {
                var (vertices, faces) = Load(SimplifiedPath);
                var mesh = new TriangleMesh(Allocator.Persistent);
                try {
                    mesh.Vertices.AddRange(vertices);
                    mesh.Faces.AddRange(faces);
                    var watch = Stopwatch.StartNew();
                    using var unwrapped = SyncTask.Run(UnwrappedMesh.CreateAsync(mesh, Allocator.Persistent, JobWait.Blocking));
                    ulong hash = 14695981039346656037UL;
                    foreach (var uv in unwrapped.UV) {
                        hash = (hash ^ math.hash(uv)) * 1099511628211UL;
                    }
                    foreach (var f in unwrapped.Faces) {
                        hash = (hash ^ math.hash(f)) * 1099511628211UL;
                    }
                    Debug.Log($"BENCH unwrap run {rep}: {watch.ElapsedMilliseconds} ms, {unwrapped.Positions.Length} vertices, hash {hash:X16}");
                } finally {
                    mesh.Dispose();
                    vertices.Dispose();
                    faces.Dispose();
                }
                yield return null;
            }
        }

        /// <summary>Times the bake on the unwrapped simplified shell, with the cached voxels of <see cref="RealImageTest"/>.</summary>
        [UnityTest, Timeout(1800000)]
        public IEnumerator Bake_EachPart() {
            string voxels = RealMeshTest.Stem(RealImageTest.Picture) + ".voxels";
            if (!File.Exists(SimplifiedPath) || !File.Exists(voxels)) {
                Assert.Ignore("Run RealImageTest and Simplify_GivesTheSameMesh first.");
            }
            var (shape, texture) = VoxelCache.Load(voxels);
            var (vertices, faces) = Load(SimplifiedPath);
            var shell = new TriangleMesh(Allocator.Persistent);
            using var steps = new TexturedMesh.Steps();
            try {
                shell.Vertices.AddRange(vertices);
                shell.Faces.AddRange(faces);
                steps.ExtractAsync(shape, JobWait.Blocking).GetAwaiter().GetResult();
                steps.Shell = shell;
                steps.UnwrapAsync(JobWait.Blocking).GetAwaiter().GetResult();
                int reps = int.Parse(Environment.GetEnvironmentVariable("BLIP_REPS") ?? "3");
                for (int rep = 0; rep < reps; rep++) {
                    var watch = Stopwatch.StartNew();
                    var textured = SyncTask.Run(steps.BakeAsync(texture, 2048, JobWait.Blocking));
                    long ms = watch.ElapsedMilliseconds;
                    ulong hash = 14695981039346656037UL;
                    foreach (var c in textured.BaseColor.GetPixelData<UnityEngine.Color32>(0)) {
                        hash = (hash ^ (uint)(c.r | c.g << 8 | c.b << 16 | c.a << 24)) * 1099511628211UL;
                    }
                    foreach (var c in textured.MetallicRoughness.GetPixelData<UnityEngine.Color32>(0)) {
                        hash = (hash ^ (uint)(c.r | c.g << 8 | c.b << 16 | c.a << 24)) * 1099511628211UL;
                    }
                    Debug.Log($"BENCH bake run {rep}: {ms} ms, hash {hash:X16}");
                    textured.Dispose();
                    yield return null;
                }
            } finally {
                shell.Dispose();
                vertices.Dispose();
                faces.Dispose();
            }
        }

        private static void Save(string path, TriangleMesh mesh) {
            using var writer = new BinaryWriter(File.Create(path));
            writer.Write(mesh.Vertices.Length);
            writer.Write(mesh.Vertices.AsArray().Reinterpret<byte>(12).ToArray());
            writer.Write(mesh.Faces.Length);
            writer.Write(mesh.Faces.AsArray().Reinterpret<byte>(12).ToArray());
        }

        private static void MakeShell() {
            string voxels = RealMeshTest.Stem(RealImageTest.Picture) + ".voxels";
            if (!File.Exists(voxels)) {
                Assert.Ignore($"No cached voxels at {voxels}: run RealImageTest first.");
            }
            var (shape, _) = VoxelCache.Load(voxels);
            using var steps = new TexturedMesh.Steps();
            steps.ExtractAsync(shape, JobWait.Blocking).GetAwaiter().GetResult();
            steps.RemeshAsync(shape.Resolution, JobWait.Blocking).GetAwaiter().GetResult();
            Save(ShellPath, steps.Shell);
        }

        private static (NativeArray<float3>, NativeArray<int3>) LoadShell() => Load(ShellPath);

        private static (NativeArray<float3>, NativeArray<int3>) Load(string path) {
            using var reader = new BinaryReader(File.OpenRead(path));
            int count = reader.ReadInt32();
            using var vertexBytes = new NativeArray<byte>(reader.ReadBytes(count * 12), Allocator.Temp);
            var vertices = new NativeArray<float3>(vertexBytes.Reinterpret<float3>(1), Allocator.Persistent);
            count = reader.ReadInt32();
            using var faceBytes = new NativeArray<byte>(reader.ReadBytes(count * 12), Allocator.Temp);
            var faces = new NativeArray<int3>(faceBytes.Reinterpret<int3>(1), Allocator.Persistent);
            return (vertices, faces);
        }

        private static ulong Hash(TriangleMesh mesh) {
            ulong hash = 14695981039346656037UL;
            foreach (var v in mesh.Vertices) {
                hash = (hash ^ math.hash(v)) * 1099511628211UL;
            }
            foreach (var f in mesh.Faces) {
                hash = (hash ^ math.hash(f)) * 1099511628211UL;
            }
            return hash;
        }
    }
}
