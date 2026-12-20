using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using Doji.AI.Blip3D.Editor;
using NUnit.Framework;
using UnityEditor;
using UnityEngine;
using UnityEngine.TestTools;
using UnityEngine.UIElements;
using Object = UnityEngine.Object;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>The window of BLIP-3D, its file names, and its progress.</summary>
    public class WindowTest {

        private const string Folder = "Assets/BLIP-3D-Test";
        private const BindingFlags Any = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic;

        [TestCase("A red chair", "A red chair")]
        [TestCase("  a \"brass\" telescope,\n on a tripod / stand ", "a brass telescope on a tripod stand")]
        [TestCase("one two three four five six seven eight nine ten", "one two three four five six seven eight")]
        [TestCase("???", "Object")]
        public void FileName_HoldsTheFirstWords(string title, string expected) {
            Assert.That(ResultLibrary.FileName(title), Is.EqualTo(expected));
        }

        [TestCase(5, "")]
        [TestCase(41, "50 s left")]
        [TestCase(100, "2 min left")]
        [TestCase(1500, "25 min left")]
        public void TimeText_IsRound(double seconds, string expected) {
            Assert.That(Blip3DWindow.TimeText(seconds), Is.EqualTo(expected));
        }

        [UnityTest]
        public IEnumerator Advanced_SetsTheSettings() {
            var window = EditorWindow.CreateWindow<Blip3DWindow>();
            try {
                window.Show();
                yield return null;
                var input = new GenerationInput { MaxTriangles = 50_000, TextureSize = 4096 };
                typeof(Blip3DWindow).GetField("_input", Any).SetValue(window, input);
                typeof(Blip3DWindow).GetMethod("ApplyInput", Any).Invoke(window, null);
                var field = window.rootVisualElement.Q(className: "blip-advanced").Q<IntegerField>();
                Assert.That(field.value, Is.EqualTo(50_000));
                foreach (var (typed, expected) in new[] { (20_000, 20_000), (5, 1_000), (int.MaxValue, 300_000) }) {
                    field.value = typed;
                    yield return null;
                    Assert.That(field.value, Is.EqualTo(expected));
                    Assert.That(input.Clone().Settings.MaxTriangles, Is.EqualTo(expected));
                }
                Assert.That(input.Settings.TextureSize, Is.EqualTo(4096));
            } finally {
                window.Close();
            }
        }

        /// <summary>Objects that an earlier version saved have no triangle count and texture size.</summary>
        [Test]
        public void SavedInput_WithoutSettings_GetsTheDefaults() {
            string path = Path.Combine(Application.temporaryCachePath, "library.asset");
            var library = ScriptableObject.CreateInstance<OldLibrary>();
            library.Inputs.Add(new GenerationInput { Seed = 7, MaxTriangles = 1, TextureSize = 1 });
            UnityEditorInternal.InternalEditorUtility.SaveToSerializedFileAndForget(new Object[] { library }, path, true);
            Object.DestroyImmediate(library);
            var lines = File.ReadAllLines(path);
            var old = lines.Where(l => !l.Contains("MaxTriangles:") && !l.Contains("TextureSize:")).ToArray();
            Assert.That(old.Length, Is.EqualTo(lines.Length - 2));
            File.WriteAllLines(path, old);
            var loaded = (OldLibrary)UnityEditorInternal.InternalEditorUtility.LoadSerializedFileAndForget(path)[0];
            File.Delete(path);
            var settings = loaded.Inputs[0].Settings;
            Object.DestroyImmediate(loaded);
            Assert.That((settings.Seed, settings.MaxTriangles, settings.TextureSize), Is.EqualTo((7, 200_000, 2048)));
        }

        [TestCase(false)]
        [TestCase(true)]
        public void Progress_NeverGoesBack(bool high) {
            var reports = new List<GenerationProgress>();
            var plan = new ProgressPlan(high, new Recorder(reports));
            foreach (GenerationWork work in Enum.GetValues(typeof(GenerationWork))) {
                if (!high && work is GenerationWork.Upsample or GenerationWork.FineShapeFlow) {
                    continue;
                }
                plan.Begin(work);
                plan.Report(0.5f);
                plan.Report(1);
            }
            Assert.That(reports.Select(r => r.Fraction), Is.Ordered);
            Assert.That(reports.Select(r => r.Stage), Is.Ordered);
            Assert.That(reports.Last().Fraction, Is.EqualTo(1).Within(1e-5));
            foreach (var stage in reports.GroupBy(r => r.Stage)) {
                Assert.That(stage.Select(r => r.StageFraction), Is.Ordered, stage.Key.ToString());
                Assert.That(stage.Last().StageFraction, Is.EqualTo(1).Within(1e-5), stage.Key.ToString());
            }
        }

        private sealed class Recorder : IProgress<GenerationProgress> {
            private readonly List<GenerationProgress> _reports;

            public Recorder(List<GenerationProgress> reports) => _reports = reports;

            public void Report(GenerationProgress value) => _reports.Add(value);
        }

        /// <summary>
        /// Writes a picture of the window in each of its states to .cache/window, in both themes and at two widths. Takes
        /// the objects of the Real tests from .cache/real.
        /// </summary>
        [Explicit("Writes pictures to look at.")]
        [UnityTest, Timeout(600000)]
        public IEnumerator Screenshots() {
            var library = ResultLibrary.instance;
            var results = (List<ResultLibrary.Result>)typeof(ResultLibrary).GetField("_results", Any).GetValue(library);
            var before = results.ToArray();
            results.Clear();
            string picture = CacheFiles.Path("real", "typewriter.png", "tools/make_dino_reference.py");
            var window = EditorWindow.CreateWindow<Blip3DWindow>();
            try {
                yield return Capture(window, "1_empty", new GenerationInput());
                typeof(Blip3DWindow).GetField("_showAdvanced", Any).SetValue(window, true);
                yield return Capture(window, "1_advanced", new GenerationInput());
                typeof(Blip3DWindow).GetField("_showAdvanced", Any).SetValue(window, false);
                yield return Capture(window, "2_pictures_empty", new GenerationInput { UseImages = true });
                yield return Capture(window, "3_pictures", new GenerationInput { UseImages = true, Images = { picture } });

                var input = new GenerationInput { Prompt = "An old mechanical typewriter with round keys", Seed = 4711 };
                typeof(GenerationSession).GetProperty("Error", Any).SetValue(null, "The models are not downloaded.");
                yield return Capture(window, "4_error", input);
                typeof(GenerationSession).GetProperty("Error", Any).SetValue(null, null);

                var session = (GenerationSession)typeof(GenerationSession).GetConstructors(Any)[0].Invoke(new object[] { input });
                void Run(GenerationStage stage, float fraction, double left, ObjectModel preview) {
                    typeof(GenerationSession).GetProperty("Progress", Any).SetValue(session, new GenerationProgress(stage, 0.5f, fraction));
                    typeof(GenerationSession).GetProperty("Preview", Any).SetValue(session, preview);
                    typeof(GenerationSession).GetField("_estimatedEnd", Any).SetValue(session, EditorApplication.timeSinceStartup + left);
                }
                typeof(GenerationSession).GetProperty("Current", Any).SetValue(null, session);
                typeof(Blip3DWindow).GetField("_showRun", Any).SetValue(window, true);
                Run(GenerationStage.Structure, 0.1f, 400, null);
                yield return Capture(window, "5_running", input);

                var (shape, _) = VoxelCache.Load(RealMeshTest.Stem("typewriter") + ".voxels");
                var occupied = new bool[32 * 32 * 32];
                int cell = shape.Resolution / 32;
                for (int i = 0; i < shape.Coords.Length; i += 3) {
                    occupied[(shape.Coords[i] / cell * 32 + shape.Coords[i + 1] / cell) * 32 + shape.Coords[i + 2] / cell] = true;
                }
                var voxels = ObjectModel.FromVoxels(new VoxelGrid(32, occupied));
                Run(GenerationStage.Shape, 0.3f, 200, voxels);
                yield return Capture(window, "6_structure", input);
                var create = ObjectModel.FromShapeAsync(shape);
                while (!create.IsCompleted) {
                    yield return null;
                }
                Run(GenerationStage.Texture, 0.6f, 100, create.Result);
                yield return Capture(window, "7_shape", input);
                typeof(GenerationSession).GetProperty("Current", Any).SetValue(null, null);
                typeof(Blip3DWindow).GetField("_showRun", Any).SetValue(window, false);

                Directory.CreateDirectory(Folder);
                foreach (string name in new[] { "shape_a_red_chair", "shape_typewriter" }) {
                    File.Copy(Path.Combine(CacheFiles.Root, "real", name + ".glb"), $"{Folder}/{name}.glb", true);
                    AssetDatabase.ImportAsset($"{Folder}/{name}.glb");
                    library.Add($"{Folder}/{name}.glb", input);
                }
                yield return Capture(window, "8_result", input);
                voxels.Destroy();
                create.Result.Destroy();
            } finally {
                typeof(GenerationSession).GetProperty("Current", Any).SetValue(null, null);
                window.Close();
                AssetDatabase.DeleteAsset(Folder);
                results.Clear();
                results.AddRange(before);
                typeof(ResultLibrary).GetMethod("Save", Any).Invoke(library, new object[] { true });
            }
        }

        /// <summary>
        /// Makes an object as the window does, with the files of AI Model Hub, and logs the longest frames of each stage.
        /// </summary>
        [Explicit("Runs the real models.")]
        [UnityTest, Timeout(3600000)]
        public IEnumerator Session_MakesAnAsset() {
            var library = ResultLibrary.instance;
            string modelFolder = GenerationSession.ModelFolder, outputFolder = library.Folder;
            string picture = CacheFiles.Path("real", "typewriter.png", "tools/make_dino_reference.py");
            ResultLibrary.Result made = null;
            void OnFinished(ResultLibrary.Result result) => made = result;
            GenerationSession.Finished += OnFinished;
            var window = EditorWindow.CreateWindow<Blip3DWindow>();
            try {
                GenerationSession.ModelFolder = "";
                library.Folder = Folder;
                var input = new GenerationInput { UseImages = true, Images = { picture }, Seed = 42 };
                typeof(Blip3DWindow).GetField("_input", Any).SetValue(window, input);
                typeof(Blip3DWindow).GetField("_randomSeed", Any).SetValue(window, false);
                typeof(Blip3DWindow).GetMethod("ApplyInput", Any).Invoke(window, null);
                window.position = new Rect(60, 60, 980, 640);
                window.Show();
                typeof(Blip3DWindow).GetMethod("Generate", Any).Invoke(window, null);
                Assert.That(GenerationSession.Current, Is.Not.Null);

                var longest = new SortedDictionary<GenerationStage, (double Longest, double Total)>();
                var seen = new HashSet<GenerationStage>();
                double before = EditorApplication.timeSinceStartup;
                while (GenerationSession.Current is { } session) {
                    var stage = session.Progress.Stage;
                    if (session.Progress.StageFraction > 0.4f && seen.Add(stage)) {
                        window.Repaint();
                        yield return null;
                        Save(window, Path.Combine(CacheFiles.Root, "window", $"run_{(int)stage}_{stage}.png"));
                    }
                    yield return null;
                    double now = EditorApplication.timeSinceStartup;
                    longest.TryGetValue(stage, out var time);
                    longest[stage] = (Math.Max(time.Longest, now - before), time.Total + now - before);
                    before = now;
                }
                Debug.Log("RUN " + string.Join(", ", longest.Select(p => $"{p.Key}: {p.Value.Total:0.0} s, longest frame {p.Value.Longest * 1000:0} ms")));
                Assert.That(GenerationSession.Error, Is.Null);
                Assert.That(made?.Asset, Is.Not.Null);
                for (int i = 0; i < 12; i++) {
                    window.Repaint();
                    yield return null;
                }
                Save(window, Path.Combine(CacheFiles.Root, "window", "run_finished.png"));
            } finally {
                GenerationSession.Finished -= OnFinished;
                GenerationSession.Current?.Cancel();
                GenerationSession.ModelFolder = modelFolder;
                window.Close();
                if (made != null) {
                    library.Delete(made);
                }
                library.Folder = outputFolder;
                AssetDatabase.DeleteAsset(Folder);
            }
        }

        [Explicit("Runs the real models.")]
        [UnityTest, Timeout(600000)]
        public IEnumerator Session_StopsWhenCancelled() {
            string modelFolder = GenerationSession.ModelFolder;
            string picture = CacheFiles.Path("real", "typewriter.png", "tools/make_dino_reference.py");
            int count = ResultLibrary.instance.Results.Count;
            try {
                GenerationSession.ModelFolder = "";
                GenerationSession.Start(new GenerationInput { UseImages = true, Images = { picture }, Seed = 42 });
                while (GenerationSession.Current is { } session && session.Progress.Stage < GenerationStage.Structure) {
                    yield return null;
                }
                for (int i = 0; i < 60; i++) {
                    yield return null;
                }
                Assert.That(GenerationSession.Current, Is.Not.Null);
                double start = EditorApplication.timeSinceStartup;
                GenerationSession.Current.Cancel();
                while (GenerationSession.Current != null) {
                    yield return null;
                }
                Debug.Log($"CANCEL took {EditorApplication.timeSinceStartup - start:0.00} s");
                Assert.That(GenerationSession.Error, Is.Null);
                Assert.That(ResultLibrary.instance.Results.Count, Is.EqualTo(count));
            } finally {
                GenerationSession.ModelFolder = modelFolder;
            }
        }

        /// <summary>A prompt gives voxels. The later stages are those of <see cref="Session_MakesAnAsset"/>.</summary>
        [Explicit("Runs the real models.")]
        [UnityTest, Timeout(600000)]
        public IEnumerator Session_ShowsTheFormOfAPrompt() {
            string modelFolder = GenerationSession.ModelFolder;
            var window = EditorWindow.CreateWindow<Blip3DWindow>();
            try {
                GenerationSession.ModelFolder = "";
                var input = new GenerationInput { Prompt = "a red chair", Seed = 42 };
                GenerationSession.Start(input);
                while (GenerationSession.Current is { Preview: null }) {
                    yield return null;
                }
                Assert.That(GenerationSession.Error, Is.Null);
                Assert.That(GenerationSession.Current, Is.Not.Null);
                typeof(Blip3DWindow).GetField("_showRun", Any).SetValue(window, true);
                yield return Capture(window, "run_prompt", input);
            } finally {
                GenerationSession.Current?.Cancel();
                GenerationSession.ModelFolder = modelFolder;
                window.Close();
            }
            while (GenerationSession.Current != null) {
                yield return null;
            }
        }

        private static IEnumerator Capture(EditorWindow window, string name, GenerationInput input) {
            typeof(Blip3DWindow).GetField("_input", Any).SetValue(window, input);
            foreach (var (suffix, width, height, light) in new[] {
                ("", 980, 640, false), ("_light", 980, 640, true), ("_narrow", 340, 700, false),
            }) {
                window.position = new Rect(60, 60, width, height);
                window.rootVisualElement.Clear();
                typeof(Blip3DWindow).GetMethod("CreateGUI", Any).Invoke(window, null);
                window.rootVisualElement.Q(className: "blip").EnableInClassList("blip--light", light);
                window.Show();
                for (int i = 0; i < 12; i++) {
                    window.Repaint();
                    yield return null;
                }
                Save(window, Path.Combine(CacheFiles.Root, "window", name + suffix + ".png"));
            }
        }

        /// <summary>The window draws itself, so other programs on the screen do not show.</summary>
        private static void Save(EditorWindow window, string path) {
            float scale = EditorGUIUtility.pixelsPerPoint;
            int width = Mathf.RoundToInt(window.position.width * scale), height = Mathf.RoundToInt(window.position.height * scale);
            var view = typeof(EditorWindow).GetField("m_Parent", Any).GetValue(window);
            var grab = view.GetType().GetMethod("GrabPixels", Any, null, new[] { typeof(RenderTexture), typeof(Rect) }, null);
            var target = new RenderTexture(width, height, 0, RenderTextureFormat.ARGB32, RenderTextureReadWrite.Linear);
            grab.Invoke(view, new object[] { target, new Rect(0, 0, width, height) });
            var active = RenderTexture.active;
            RenderTexture.active = target;
            var image = new Texture2D(width, height, TextureFormat.RGB24, false);
            image.ReadPixels(new Rect(0, 0, width, height), 0, 0);
            RenderTexture.active = active;
            // GrabPixels writes the rows from the top.
            var pixels = image.GetPixels32();
            var flipped = new Color32[pixels.Length];
            for (int y = 0; y < height; y++) {
                Array.Copy(pixels, y * width, flipped, (height - 1 - y) * width, width);
            }
            image.SetPixels32(flipped);
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            File.WriteAllBytes(path, image.EncodeToPNG());
            target.Release();
            Object.DestroyImmediate(target);
            Object.DestroyImmediate(image);
        }
    }
}
