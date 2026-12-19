using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using UnityEditor;
using UnityEngine;
using Object = UnityEngine.Object;

namespace Doji.AI.Blip3D.Editor {

    /// <summary>
    /// The generation that runs in the Editor. It belongs to no window: closing the window does not stop it, and a window
    /// that opens later shows it.
    /// </summary>
    /// <remarks>
    /// Scripts do not reload while it runs, because that would end it. It also shows in Unity's list of background tasks.
    /// </remarks>
    internal sealed class GenerationSession {

        private const string FolderKey = "Doji.Blip3D.ModelFolder";

        // Before this part is done, an estimate of the remaining time says little.
        private const float MinFractionForEstimate = 0.06f;

        private readonly CancellationTokenSource _cancellation = new();
        private double _workStarted, _estimatedEnd;
        private int _task;

        /// <summary>The running generation, or null.</summary>
        public static GenerationSession Current { get; private set; }

        /// <summary>Raised when the state, the progress or the preview of the generation changes.</summary>
        public static event Action Changed;

        /// <summary>Raised with each finished object.</summary>
        public static event Action<ResultLibrary.Result> Finished;

        /// <summary>Why the last generation failed, or null.</summary>
        public static string Error { get; private set; }

        /// <summary>A folder of the user with the model files, or an empty string for those of AI Model Hub.</summary>
        public static string ModelFolder {
            get => EditorPrefs.GetString(FolderKey, "");
            set => EditorPrefs.SetString(FolderKey, value ?? "");
        }

        public GenerationInput Input { get; }
        public GenerationProgress Progress { get; private set; }

        /// <summary>What the stages have made so far, or null.</summary>
        public ObjectModel Preview { get; private set; }

        public bool IsCancelling => _cancellation.IsCancellationRequested;

        /// <summary>The estimated seconds until the end, or null while there is no estimate.</summary>
        public double? SecondsLeft => _estimatedEnd > 0 ? Math.Max(0, _estimatedEnd - EditorApplication.timeSinceStartup) : null;

        private GenerationSession(GenerationInput input) {
            Input = input;
        }

        public static void ClearError() {
            Error = null;
            Changed?.Invoke();
        }

        /// <summary>Starts a generation. Does nothing while another one runs.</summary>
        public static void Start(GenerationInput input) {
            if (Current != null) {
                return;
            }
            Error = null;
            Current = new GenerationSession(input.Clone());
            _ = Current.RunAsync();
        }

        public void Cancel() {
            _cancellation.Cancel();
            Changed?.Invoke();
        }

        private async Task RunAsync() {
            EditorApplication.LockReloadAssemblies();
            EditorApplication.update += KeepUpdating;
            EditorApplication.playModeStateChanged += OnPlayModeChanged;
            _task = UnityEditor.Progress.Start("BLIP-3D", Input.Title);
            UnityEditor.Progress.RegisterCancelCallback(_task, () => {
                Cancel();
                return true;
            });
            ResultLibrary.Result result = null;
            var status = UnityEditor.Progress.Status.Failed;
            Changed?.Invoke();
            try {
                string path = await GenerateAsync();
                result = ResultLibrary.instance.Add(path, Input);
                status = UnityEditor.Progress.Status.Succeeded;
            } catch (OperationCanceledException) {
                status = UnityEditor.Progress.Status.Canceled;
            } catch (FileNotFoundException e) {
                // The user declined the download in the prompt of AI Model Hub, or it failed there.
                Error = "The models are not downloaded.";
                Debug.LogWarning(e.Message);
            } catch (Exception e) {
                Error = e.Message;
                Debug.LogException(e);
            } finally {
                UnityEditor.Progress.Finish(_task, status);
                EditorApplication.playModeStateChanged -= OnPlayModeChanged;
                EditorApplication.update -= KeepUpdating;
                EditorApplication.UnlockReloadAssemblies();
                _cancellation.Dispose();
                Current = null;
            }
            if (result != null) {
                Finished?.Invoke(result);
            }
            Changed?.Invoke();
            Preview?.Destroy();
            if (_playWhenStopped) {
                EditorApplication.EnterPlaymode();
            }
        }

        private async Task<string> GenerateAsync() {
            var pipeline = new Blip3DPipeline(ModelFolder) {
                StructureReady = voxels => Show(ObjectModel.FromVoxels(voxels)),
                ShapeReady = shape => _ = ShowShapeAsync(shape),
            };
            var settings = new GenerationSettings { Quality = Input.Quality, Seed = Input.Seed };
            var progress = new Reporter(this);
            using var mesh = Input.UseImages
                ? await pipeline.GenerateAsync(LoadImages(), settings, progress, _cancellation.Token)
                : await pipeline.GenerateAsync(Input.Prompt, settings, progress, _cancellation.Token);
            string path = ResultLibrary.instance.NewAssetPath(Input);
            if (!await GlbExport.SaveAsync(path, mesh)) {
                throw new IOException($"The object could not be written to {path}.");
            }
            AssetDatabase.ImportAsset(path);
            return path;
        }

        private IReadOnlyList<ConditionImage> LoadImages() => Input.Images.Select(path => {
            var texture = InputImage.Load(path);
            if (texture == null) {
                throw new IOException($"The picture {path} cannot be read.");
            }
            try {
                return ConditionImage.FromTexture(texture);
            } finally {
                Object.DestroyImmediate(texture);
            }
        }).ToArray();

        private async Task ShowShapeAsync(ShapeVoxels shape) {
            try {
                var model = await ObjectModel.FromShapeAsync(shape);
                if (Current != this) {
                    model?.Destroy();
                } else if (model != null) {
                    Show(model);
                }
            } catch (Exception e) {
                // The preview is extra: the generation goes on without it.
                Debug.LogException(e);
            }
        }

        private void Show(ObjectModel model) {
            var before = Preview;
            Preview = model;
            Changed?.Invoke();
            before?.Destroy();
        }

        private void Report(GenerationProgress value) {
            double now = EditorApplication.timeSinceStartup;
            if (value.Stage != GenerationStage.Models) {
                if (_workStarted == 0) {
                    _workStarted = now;
                }
                if (value.Fraction > MinFractionForEstimate) {
                    _estimatedEnd = _workStarted + (now - _workStarted) / value.Fraction;
                }
            }
            Progress = value;
            UnityEditor.Progress.Report(_task, value.Fraction);
            Changed?.Invoke();
        }

        /// <summary>Without this, an Editor in the background updates rarely, and the generation with it.</summary>
        private static void KeepUpdating() => EditorApplication.QueuePlayerLoopUpdate();

        private bool _playWhenStopped;

        private void OnPlayModeChanged(PlayModeStateChange change) {
            if (change != PlayModeStateChange.ExitingEditMode) {
                return;
            }
            EditorApplication.isPlaying = false;
            if (EditorUtility.DisplayDialog("BLIP-3D", "Entering Play mode stops the generation.", "Stop and Play", "Keep Generating")) {
                _playWhenStopped = true;
                Cancel();
            }
        }

        private sealed class Reporter : IProgress<GenerationProgress> {
            private readonly GenerationSession _session;

            public Reporter(GenerationSession session) => _session = session;

            public void Report(GenerationProgress value) => _session.Report(value);
        }
    }
}
