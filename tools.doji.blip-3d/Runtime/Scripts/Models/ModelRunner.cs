using System;
using System.Collections;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Runs one network of the cascade on a <see cref="Worker"/>. The weights stay in the <see cref="ModelFile"/>
    /// until the first run, and leave the GPU with <see cref="Unload"/>, so that one stage at a time takes VRAM.
    /// </summary>
    public abstract class ModelRunner : IDisposable {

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
        /// The layers go to the GPU in parts of <see cref="LayersPerSubmission"/>. Without parts, Direct3D 12 gets one
        /// run of a large flow (several seconds) as one submission, and Windows resets the GPU after about 2 seconds
        /// (device removed, 887a0006).
        /// </remarks>
        protected async Task RunAsync(bool sync) {
            var worker = Worker;
            _commandBuffer ??= new UnityEngine.Rendering.CommandBuffer { name = GetType().Name };
            int layers = 0;
            IEnumerator schedule = _commandBuffer.ScheduleInParts(worker,
                () => ++layers % Math.Min(LayersPerSubmission, _layersPerFrame) == 0);
            while (schedule.MoveNext()) {
                if (!sync && layers % _layersPerFrame == 0) {
                    await Task.Yield();
                }
            }
        }

        /// <summary>The number of layers in one GPU submission.</summary>
        private const int LayersPerSubmission = 64;

        private UnityEngine.Rendering.CommandBuffer _commandBuffer;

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
            _commandBuffer ??= new UnityEngine.Rendering.CommandBuffer { name = GetType().Name };
            try {
                IEnumerator schedule = _commandBuffer.ScheduleInParts(worker, () => true);
                var watch = System.Diagnostics.Stopwatch.StartNew();
                int i = 0;
                while (schedule.MoveNext()) {
                    UnityEngine.Rendering.AsyncGPUReadback.Request(fence).WaitForCompletion();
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
        /// Frees the GPU memory of the model. The next run uploads the weights from the file again.
        /// </summary>
        public void Unload() {
            _worker?.Dispose();
            _worker = null;
            _commandBuffer?.Release();
            _commandBuffer = null;
        }

        public virtual void Dispose() {
            Unload();
            _file.Dispose();
        }
    }
}
