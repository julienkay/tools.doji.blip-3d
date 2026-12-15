using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Doji.Gguf;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The conditioning of a tower: its connector over the Qwen hidden states, the fixed segment, patch and view
    /// codes, and the DINO tokens, for both halves of classifier-free guidance.
    /// </summary>
    public sealed class Conditioning : IDisposable {

        /// <summary>A large negative score for the keys of structural tokens, as a boolean mask in torch.</summary>
        private const float Masked = -1e9f;

        private readonly GgufFile _file;
        private readonly BackendType _backend;
        private readonly Dictionary<Modality, Runner> _runners = new();

        internal Conditioning(GgufFile file, BackendType backend) {
            _file = file;
            _backend = backend;
        }

        /// <summary>
        /// The tokens of <paramref name="record"/> for this tower: <c>pair</c> (2, tokens, channels), the conditional
        /// then the unconditional tokens, and <c>conditional</c> (1, tokens, channels). The caller owns both.
        /// </summary>
        public async Task<(Tensor<float> pair, Tensor<float> conditional)> ExecuteAsync(ConditionRecord record, bool sync = false) {
            if (!_runners.TryGetValue(record.Modality, out var runner)) {
                bool image = record.Modality != Modality.Text;
                runner = new Runner(TowerGguf.BuildConditioning(_file, image, record.Modality == Modality.MultiView), _backend);
                _runners[record.Modality] = runner;
            }
            return await runner.ExecuteAsync(record, sync);
        }

        /// <summary>Frees the GPU memory of the connector.</summary>
        public void Unload() {
            foreach (var runner in _runners.Values) {
                runner.Unload();
            }
        }

        public void Dispose() {
            foreach (var runner in _runners.Values) {
                runner.Dispose();
            }
            _runners.Clear();
        }

        private sealed class Runner : ModelRunner {

            public Runner(ModelFile file, BackendType backend) : base(file, backend, layersPerFrame: 100) { }

            public async Task<(Tensor<float>, Tensor<float>)> ExecuteAsync(ConditionRecord record, bool sync) {
                int t = record.QwenTokens;
                var mask = new float[t];
                var kept = new List<int>(t);
                for (int i = 0; i < t; i++) {
                    mask[i] = record.QwenKeep[i] ? 0f : Masked;
                    if (record.QwenKeep[i]) {
                        kept.Add(i);
                    }
                }
                var owned = new List<Tensor>();
                T Own<T>(T tensor) where T : Tensor {
                    owned.Add(tensor);
                    return tensor;
                }
                try {
                    SetInput("qwen", record.Qwen);
                    SetInput("qwen_mask", Own(new Tensor<float>(new TensorShape(1, 1, 1, t), mask)));
                    SetInput("kept", Own(new Tensor<int>(new TensorShape(kept.Count), kept.ToArray())));
                    if (record.Modality != Modality.Text) {
                        var rcWeight = new float[t];
                        for (int i = 0; i < t; i++) {
                            rcWeight[i] = record.QwenRc[2 * i] >= 0 ? 1f : 0f;
                        }
                        SetInput("qwen_rc", Own(new Tensor<float>(new TensorShape(1, t, 2), record.QwenRc)));
                        SetInput("qwen_rc_weight", Own(new Tensor<float>(new TensorShape(1, t, 1), rcWeight)));
                        SetInput("dino", record.Dino);
                        SetInput("dino_views", Own(new Tensor<int>(new TensorShape(record.DinoTokens), record.DinoViews)));
                        if (record.Modality == Modality.MultiView) {
                            var views = new int[t];
                            var weight = new float[t];
                            for (int i = 0; i < t; i++) {
                                views[i] = Math.Max(record.QwenViews[i], 0);
                                weight[i] = record.QwenViews[i] >= 0 ? 1f : 0f;
                            }
                            SetInput("qwen_views", Own(new Tensor<int>(new TensorShape(t), views)));
                            SetInput("qwen_views_weight", Own(new Tensor<float>(new TensorShape(1, t, 1), weight)));
                        }
                    }
                    await RunAsync(sync);
                    return ((Tensor<float>)Worker.TakeOutput(0), (Tensor<float>)Worker.TakeOutput(1));
                } finally {
                    foreach (var tensor in owned) {
                        tensor.Dispose();
                    }
                }
            }
        }
    }
}
