using System.Collections;
using System.Diagnostics;
using System.IO;
using NUnit.Framework;
using UnityEngine.TestTools;
using Debug = UnityEngine.Debug;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The mesh, preview, OBJ and GLB of the chair of <see cref="RealShapeTest"/>, from the voxels that test saved in
    /// .cache/real. It runs no model, so a change to the mesh or the export takes seconds to check.
    /// </summary>
    public class RealMeshTest {

        internal const string Caption = "a red chair";

        internal static string VoxelsPath => Path.Combine(CacheFiles.Root, "real", "shape_" + Caption.Replace(' ', '_') + ".voxels");

        [UnityTest]
        public IEnumerator CachedVoxels_GiveTheMeshAndGlb() {
            if (!File.Exists(VoxelsPath)) {
                Assert.Ignore($"No cached voxels at {VoxelsPath}: run RealShapeTest first.");
            }
            var (shape, texture) = VoxelCache.Load(VoxelsPath);
            return Write(shape, texture);
        }

        /// <summary>Writes the textured mesh as OBJ and PNG preview, and the GLB file, to .cache/real.</summary>
        internal static IEnumerator Write(ShapeVoxels shape, TextureVoxels texture) {
            string stem = Path.Combine(CacheFiles.Root, "real", "shape_" + Caption.Replace(' ', '_'));
            var watch = Stopwatch.StartNew();
            var mesh = FlexibleDualGrid.ToMesh(shape, texture);
            Debug.Log($"Mesh of {mesh.vertexCount} vertices, {mesh.triangles.Length / 3} triangles in {watch.ElapsedMilliseconds} ms");
            ObjFile.Write(stem + "_textured_mesh.obj", mesh);
            MeshPreview.Render(mesh, stem + "_textured_mesh.png");
            UnityEngine.Object.DestroyImmediate(mesh);

            string glb = stem + ".glb";
            watch.Restart();
            var task = GlbExport.SaveAsync(glb, shape, texture);
            while (!task.IsCompleted) {
                yield return null;
            }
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
