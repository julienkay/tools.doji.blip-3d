using Doji.AI.ModelHub;
using System;
using System.Globalization;
using System.IO;
using System.Linq;
using NUnit.Framework;
using Unity.InferenceEngine;
using UnityEngine;

namespace Doji.AI.Blip3D.Tests {

    internal static class TestUtils {

        /// <summary>The values of Resources/<paramref name="name"/>.txt, written by tools/tiny_pipelines.</summary>
        public static float[] LoadFromFile(string name) {
            var asset = Resources.Load<TextAsset>(name);
            Assert.That(asset, Is.Not.Null, $"Reference data {name} is missing. Run tools/tiny_pipelines.");
            return asset.text.Split(',').Select(s => float.Parse(s, CultureInfo.InvariantCulture)).ToArray();
        }

        /// <summary>The values of a .txt file outside the package, such as the fixtures of the real models.</summary>
        public static float[] LoadFromPath(string path) {
            return File.ReadAllText(path).Split(',').Select(s => float.Parse(s, CultureInfo.InvariantCulture)).ToArray();
        }

        public static Tensor<float> LoadTensor(string name, TensorShape shape) => new(shape, LoadFromFile(name));

        public static int[] LoadInts(string name) => LoadFromFile(name).Select(v => (int)v).ToArray();

        public static bool[] LoadBools(string name) => LoadFromFile(name).Select(v => v != 0).ToArray();

        /// <summary>
        /// Asserts that every value is within <paramref name="tolerance"/> of the largest expected magnitude (at least
        /// 1), and reports the largest difference.
        /// </summary>
        public static void AssertClose(float[] expected, float[] actual, float tolerance, string what) {
            Assert.That(actual.Length, Is.EqualTo(expected.Length), $"{what}: number of values");
            float scale = Math.Max(1f, expected.Max(Math.Abs));
            float worst = 0;
            int at = 0;
            for (int i = 0; i < expected.Length; i++) {
                Assert.That(float.IsFinite(actual[i]), $"{what}: value {i} is {actual[i]}");
                float d = Math.Abs(expected[i] - actual[i]);
                if (d > worst) {
                    worst = d;
                    at = i;
                }
            }
            Debug.Log($"{what}: largest difference {worst:e2} at {at} (scale {scale:g3})");
            Assert.That(worst, Is.LessThanOrEqualTo(tolerance * scale),
                $"{what}: value {at} is {actual[at]}, expected {expected[at]}");
        }
    }

    /// <summary>
    /// Files that the tools/ scripts write to .cache of the repository: the tiny random test models in .cache/tiny,
    /// converted real models in .cache/gguf and reference data in .cache/real. The published real models come from AI Model
    /// Hub. A test that needs a missing file is ignored.
    /// </summary>
    internal static class CacheFiles {

        /// <summary>The .cache folder of the repository.</summary>
        public static string Root {
            get {
                var info = UnityEditor.PackageManager.PackageInfo.FindForAssembly(typeof(Tower).Assembly);
                return System.IO.Path.Combine(System.IO.Path.GetDirectoryName(info.resolvedPath), ".cache");
            }
        }

        /// <summary>The path of a real model: in .cache/gguf if it is there, or else in AI Model Hub. The file does not exist
        /// if neither has it.</summary>
        public static string Model(string file) {
            string path = System.IO.Path.Combine(Root, "gguf", file);
            if (File.Exists(path)) {
                return path;
            }
            try {
                return Hub.GetFilePath(Blip3DPipeline.ModelId, file);
            } catch (FileNotFoundException) {
                return path;
            }
        }

        public static string Path(string folder, string file, string howToMake) {
            string path = folder == "gguf" ? Model(file) : System.IO.Path.Combine(Root, folder, file);
            if (!File.Exists(path)) {
                Assert.Ignore($"{path} is missing. Run {howToMake}.");
            }
            return path;
        }
    }

    /// <summary>
    /// The tiny random test models: doji-tech/tiny-blip3d-ss-gguf, declared in the companion project's
    /// model-hub-manifest.json. tools/tiny_pipelines/make_tiny_ss.py, make_tiny_shape.py, make_tiny_ss_dec.py,
    /// make_tiny_shape_dec.py and make_tiny_vision.py make them.
    /// </summary>
    internal static class TinyModels {

        public const string SparseStructure = "doji-tech/tiny-blip3d-ss-gguf";
    }
}
