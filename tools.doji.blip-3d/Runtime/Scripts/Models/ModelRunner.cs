using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Unity.InferenceEngine;
using UnityEngine.Rendering;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Runs one network of the cascade on a <see cref="Worker"/>. The weights stay in the <see cref="ModelFile"/>
    /// until the first run, and leave the GPU with <see cref="Unload"/>, so that one stage at a time takes VRAM.
    /// </summary>
    public abstract class ModelRunner : IDisposable {

        /// <summary>
        /// Stops the runs of all models that the current async method starts, between two parts of a run. It flows down the
        /// async calls like an argument and never reaches the caller of the method that sets it.
        /// </summary>
        internal static readonly AsyncLocal<CancellationToken> Cancellation = new();

        private readonly ModelFile _file;
        private readonly BackendType _backend;
        private readonly int _layersPerFrame;
        private Worker _worker;
        private bool _optimized;

        /// <param name="file">The model. The runner disposes it.</param>
        /// <param name="layersPerFrame">The number of layers that an async run schedules before it yields to the
        /// next frame.</param>
        protected ModelRunner(ModelFile file, BackendType backend, int layersPerFrame) {
            _file = file ?? throw new ArgumentNullException(nameof(file));
            _backend = backend;
            _layersPerFrame = layersPerFrame;
        }

        /// <summary>The backend that the worker runs on.</summary>
        public BackendType Backend => _backend;

        /// <summary>
        /// The graph edits of sentis-utils that the runner applies before it creates its first worker, or null.
        /// </summary>
        protected virtual ModelOptimizations Optimizations => null;

        /// <summary>The worker, created when it is first needed. Creating it uploads the weights.</summary>
        protected Worker Worker {
            get {
                if (_worker == null) {
                    if (!_optimized) {
                        _optimized = true;
                        var optimizations = Optimizations;
                        if (optimizations != null) {
                            _file.Optimize(optimizations);
                        }
                    }
                    _worker = _file.CreateWorker(_backend);
                }
                return _worker;
            }
        }

        /// <summary>
        /// Sets an input of the model. A disposed tensor has no data, so this throws for one.
        /// </summary>
        protected void SetInput(string name, Tensor input) {
            if (input is null) {
                throw new ArgumentNullException(name);
            }
            Ops.ThrowIfDisposed(input);
            Worker.SetInput(name, input);
        }

        /// <summary>
        /// Schedules the model on the inputs set with <see cref="SetInput"/>. With <paramref name="sync"/>, the
        /// task is complete when this method returns.
        /// </summary>
        /// <remarks>
        /// The layers go to the GPU in parts, and at most <see cref="MaxPartsInFlight"/> parts wait there. Windows resets
        /// the GPU when a part runs for about 2 seconds (device removed, 887a0006), and a long queue of parts keeps other
        /// programs from the GPU. The number of layers in a part follows the time that the last parts took, because the
        /// time of a layer grows with the square of the tokens.
        /// </remarks>
        protected async Task RunAsync(bool sync) {
            var worker = Worker;
            _commandBuffer ??= new CommandBuffer { name = GetType().Name };
            bool bounded = _backend == BackendType.GPUCompute && UnityEngine.SystemInfo.supportsAsyncGPUReadback;
            int layers = 0, inPart = 0;
            IEnumerator schedule = _commandBuffer.ScheduleInParts(worker, () => {
                layers++;
                return ++inPart >= Math.Min(_layersPerPart, _layersPerFrame);
            });
            int yielded = 0;
            while (schedule.MoveNext()) {
                Cancellation.Value.ThrowIfCancellationRequested();
                inPart = 0;
                if (bounded) {
                    await LimitPartsInFlight(sync);
                }
                if (!sync && layers - yielded >= _layersPerFrame) {
                    yielded = layers;
                    await Task.Yield();
                }
            }
            if (bounded) {
                await LimitPartsInFlight(sync);
            }
        }

        private const int MaxPartsInFlight = 2, MinLayersPerPart = 1, MaxLayersPerPart = 64;

        /// <summary>The time of a part above which the next parts get fewer layers, and below which they get more.</summary>
        private const double LongPart = 250, ShortPart = 80;

        private int _layersPerPart = 4;
        private readonly Queue<AsyncGPUReadbackRequest> _parts = new();
        private UnityEngine.ComputeBuffer _fence;
        private readonly System.Diagnostics.Stopwatch _partWatch = new();

        /// <summary>
        /// Marks the end of the part that was submitted last, and waits until fewer than <see cref="MaxPartsInFlight"/>
        /// parts are before the GPU. A readback of a small buffer is done when the GPU reaches it.
        /// </summary>
        private async Task LimitPartsInFlight(bool sync) {
            _fence ??= new UnityEngine.ComputeBuffer(1, 4);
            _parts.Enqueue(AsyncGPUReadback.Request(_fence));
            while (_parts.Count >= MaxPartsInFlight) {
                var part = _parts.Dequeue();
                if (sync) {
                    part.WaitForCompletion();
                } else {
                    while (!part.done) {
                        await Task.Yield();
                    }
                }
                // With a part always waiting behind it, the time between two ends is the time of a part.
                double milliseconds = _partWatch.Elapsed.TotalMilliseconds;
                _partWatch.Restart();
                if (milliseconds > LongPart) {
                    _layersPerPart = Math.Max(MinLayersPerPart, _layersPerPart / 2);
                } else if (milliseconds < ShortPart) {
                    _layersPerPart = Math.Min(MaxLayersPerPart, _layersPerPart + 4);
                }
            }
        }

        private CommandBuffer _commandBuffer;

        /// <summary>
        /// Runs the model on the inputs set with <see cref="SetInput"/> and waits for the GPU after each layer, to
        /// time it. For profiling only: the waits make the run much slower. Returns the time of each layer type in
        /// milliseconds, largest first, and the number of layers of each type.
        /// </summary>
        internal List<(string Layer, double Milliseconds, int Count)> ProfileLayers() {
            var worker = Worker;
            var types = new List<string>();
            _file.EditModel(m => types.AddRange(m.layers.Select(l => l.GetType().Name)));
            var fence = new UnityEngine.ComputeBuffer(1, 4);
            var totals = new Dictionary<string, (double, int)>();
            _commandBuffer ??= new CommandBuffer { name = GetType().Name };
            try {
                IEnumerator schedule = _commandBuffer.ScheduleInParts(worker, () => true);
                var watch = System.Diagnostics.Stopwatch.StartNew();
                int i = 0;
                while (schedule.MoveNext()) {
                    AsyncGPUReadback.Request(fence).WaitForCompletion();
                    string type = i < types.Count ? types[i] : "?";
                    if (watch.Elapsed.TotalMilliseconds > 300) {
                        UnityEngine.Debug.Log($"Layer {i} ({type}) took {watch.Elapsed.TotalMilliseconds:F0} ms");
                    }
                    totals.TryGetValue(type, out var t);
                    totals[type] = (t.Item1 + watch.Elapsed.TotalMilliseconds, t.Item2 + 1);
                    watch.Restart();
                    i++;
                }
            } finally {
                fence.Release();
            }
            return totals.Select(kv => (kv.Key, kv.Value.Item1, kv.Value.Item2)).OrderByDescending(e => e.Item2).ToList();
        }

        /// <summary>
        /// Frees the GPU buffers of the last run and keeps the weights on the GPU. Only when the GPU has finished the run.
        /// </summary>
        protected internal void ReleaseActivations() => _worker?.TryReleaseActivations();

        /// <summary>
        /// Frees the GPU memory of the model. The next run uploads the weights from the file again.
        /// </summary>
        public void Unload() {
            _worker?.Dispose();
            _worker = null;
            _commandBuffer?.Release();
            _commandBuffer = null;
            // A cancelled run leaves a part before the GPU.
            while (_parts.Count > 0) {
                _parts.Dequeue().WaitForCompletion();
            }
            _fence?.Release();
            _fence = null;
        }

        public virtual void Dispose() {
            Unload();
            _file.Dispose();
        }
    }
}
