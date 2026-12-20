using System.Collections;
using System.Diagnostics;
using System.IO;
using NUnit.Framework;
using UnityEngine.TestTools;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The mesh, preview, OBJ and GLB of the objects of <see cref="RealShapeTest"/> and <see cref="RealImageTest"/>, from
    /// the voxels those tests saved in .cache/real. It runs no model, so a change to the mesh or the export takes seconds to check.
    /// </summary>
    public class RealMeshTest {

        internal const string Caption = "a red chair";

        /// <summary>The path, without its extension, of the files of the object <paramref name="name"/>.</summary>
        internal static string Stem(string name) => Path.Combine(CacheFiles.Root, "real", "shape_" + name.Replace(' ', '_'));

        /// <summary>The limits of the options in the window.</summary>
        [UnityTest, Timeout(900000)]
        public IEnumerator CachedVoxels_FollowTheSettings([Values] bool largest) {
            int maxTriangles = largest ? 300_000 : 1_000, textureSize = largest ? 4096 : 1024;
            string path = Stem(RealImageTest.Picture) + ".voxels";
            if (!File.Exists(path)) {
                Assert.Ignore($"No cached voxels at {path}: run RealImageTest first.");
            }
            var (shape, texture) = VoxelCache.Load(path);
            var watch = Stopwatch.StartNew();
            int frames = 0;
            var create = TexturedMesh.CreateAsync(shape, texture, maxTriangles, textureSize, new StepLog(done =>
                Debug.Log($"SETTINGS {maxTriangles}: {done:P0} after {watch.ElapsedMilliseconds} ms, {frames} frames")));
            while (!create.IsCompleted) {
                frames++;
                yield return null;
            }
            using var mesh = create.Result;
            long triangles = 0;
            for (int i = 0; i < mesh.Mesh.subMeshCount; i++) {
                triangles += mesh.Mesh.GetIndexCount(i) / 3;
            }
            Debug.Log($"SETTINGS {maxTriangles}: {triangles} triangles, texture {mesh.BaseColor.width} after {watch.ElapsedMilliseconds} ms, {frames} frames");
            Assert.That(triangles, Is.InRange(1, maxTriangles));
            Assert.That(mesh.BaseColor.width, Is.EqualTo(textureSize));
            Assert.That(mesh.MetallicRoughness.width, Is.EqualTo(textureSize));
        }

        private sealed class StepLog : System.IProgress<float> {
            private readonly System.Action<float> _log;

            public StepLog(System.Action<float> log) => _log = log;

            public void Report(float value) => _log(value);
        }

        [UnityTest]
        public IEnumerator CachedVoxels_GiveTheMeshAndGlb([Values(Caption, RealImageTest.Picture, RealCascadeTest.Name)] string name) {
            string path = Stem(name) + ".voxels";
            if (!File.Exists(path)) {
                Assert.Ignore($"No cached voxels at {path}: run RealShapeTest or RealImageTest first.");
            }
            var (shape, texture) = VoxelCache.Load(path);
            return Write(name, shape, texture, fullDetail: name != RealCascadeTest.Name);
        }

        /// <summary>
        /// Writes the full-detail mesh as OBJ and PNG preview, and the textured mesh as GLB and PNG preview, to
        /// .cache/real. Logs the time of each step.
        /// </summary>
        /// <param name="fullDetail">Whether to write the full-detail mesh, which takes gigabytes at 1024³.</param>
        internal static IEnumerator Write(string name, ShapeVoxels shape, TextureVoxels texture, bool fullDetail = true) {
            string stem = Stem(name);
            var watch = Stopwatch.StartNew();
            if (fullDetail) {
                var mesh = FlexibleDualGrid.ToMesh(shape, texture);
                Debug.Log($"Mesh of {mesh.vertexCount} vertices, {mesh.triangles.Length / 3} triangles in {watch.ElapsedMilliseconds} ms");
                ObjFile.Write(stem + "_textured_mesh.obj", mesh);
                MeshPreview.Render(mesh, stem + "_textured_mesh.png");
                UnityEngine.Object.DestroyImmediate(mesh);
            }

            TexturedMesh textured;
            using (var steps = new TexturedMesh.Steps()) {
                void Log(string step) {
                    Debug.Log($"{step}: {watch.ElapsedMilliseconds} ms");
                    watch.Restart();
                }
                watch.Restart();
                steps.ExtractAsync(shape, JobWait.Blocking).GetAwaiter().GetResult();
                Log($"Extract ({steps.Surface.Faces.Length} faces)");
                steps.RemeshAsync(shape.Resolution, JobWait.Blocking).GetAwaiter().GetResult();
                Log($"Remesh ({steps.Shell.Faces.Length} faces)");
                int rounds = SyncTask.Run(steps.SimplifyAsync(200_000, JobWait.Blocking));
                Log($"Simplify ({steps.Shell.Faces.Length} faces, {rounds} rounds)");
                steps.UnwrapAsync(JobWait.Blocking).GetAwaiter().GetResult();
                Log($"Unwrap ({steps.Unwrapped.Positions.Length} vertices)");
                textured = SyncTask.Run(steps.BakeAsync(texture, 2048, JobWait.Blocking));
                Log("Bake");
            }
            MeshPreview.Render(textured.Mesh, stem + "_glb.png", texture: textured.BaseColor);
            File.WriteAllBytes(stem + "_base_color.png", UnityEngine.ImageConversion.EncodeToPNG(textured.BaseColor));

            string glb = stem + ".glb";
            watch.Restart();
            var task = GlbExport.SaveAsync(glb, textured);
            while (!task.IsCompleted) {
                yield return null;
            }
            textured.Dispose();
            Assert.That(task.Result, Is.True);
            Debug.Log($"Wrote {glb} ({new FileInfo(glb).Length / 1e6:F1} MB) in {watch.ElapsedMilliseconds} ms");
        }
    }

    /// <summary>Saves and loads decoded voxels, so later tests can skip the models.</summary>
    internal static class VoxelCache {

        public static void Save(string path, ShapeVoxels shape, TextureVoxels texture) {
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            using var writer = new BinaryWriter(File.Create(path));
            writer.Write(shape.Resolution);
            writer.Write(shape.VoxelMargin);
            writer.Write(shape.Channels);
            WriteInts(writer, shape.Coords);
            WriteFloats(writer, shape.Features);
            writer.Write(texture != null);
            if (texture != null) {
                writer.Write(texture.Resolution);
                writer.Write(texture.Channels);
                WriteInts(writer, texture.Coords);
                WriteFloats(writer, texture.Features);
            }
        }

        public static (ShapeVoxels, TextureVoxels) Load(string path) {
            using var reader = new BinaryReader(File.OpenRead(path));
            int resolution = reader.ReadInt32();
            float margin = reader.ReadSingle();
            int channels = reader.ReadInt32();
            var shape = new ShapeVoxels(resolution, margin, ReadInts(reader), ReadFloats(reader), channels);
            TextureVoxels texture = null;
            if (reader.ReadBoolean()) {
                int textureResolution = reader.ReadInt32();
                int textureChannels = reader.ReadInt32();
                texture = new TextureVoxels(textureResolution, ReadInts(reader), ReadFloats(reader), textureChannels);
            }
            return (shape, texture);
        }

        private static void WriteInts(BinaryWriter writer, int[] values) {
            writer.Write(values.Length);
            var bytes = new byte[values.Length * 4];
            System.Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            writer.Write(bytes);
        }

        private static void WriteFloats(BinaryWriter writer, float[] values) {
            writer.Write(values.Length);
            var bytes = new byte[values.Length * 4];
            System.Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
            writer.Write(bytes);
        }

        private static int[] ReadInts(BinaryReader reader) {
            var values = new int[reader.ReadInt32()];
            System.Buffer.BlockCopy(reader.ReadBytes(values.Length * 4), 0, values, 0, values.Length * 4);
            return values;
        }

        private static float[] ReadFloats(BinaryReader reader) {
            var values = new float[reader.ReadInt32()];
            System.Buffer.BlockCopy(reader.ReadBytes(values.Length * 4), 0, values, 0, values.Length * 4);
            return values;
        }
    }
}
