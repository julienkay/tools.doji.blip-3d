using System;
using System.Collections;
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
        protected async Task RunAsync(bool sync) {
            IEnumerator schedule = Worker.ScheduleIterable();
            int i = 0;
            while (schedule.MoveNext()) {
                if (!sync && ++i % _layersPerFrame == 0) {
                    await Task.Yield();
                }
            }
        }

        /// <summary>
        /// Frees the GPU memory of the model. The next run uploads the weights from the file again.
        /// </summary>
        public void Unload() {
            _worker?.Dispose();
            _worker = null;
        }

        public virtual void Dispose() {
            Unload();
            _file.Dispose();
        }
    }
}
