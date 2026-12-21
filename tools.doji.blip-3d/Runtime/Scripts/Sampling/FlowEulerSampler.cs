using System;
using System.Collections.Generic;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The sampler settings of one stage, blip3d's <c>StageParams</c>.
    /// </summary>
    public readonly struct StageParams {
        public int Steps { get; }
        /// <summary>The strength of classifier-free guidance; 1 for none.</summary>
        public float Cfg { get; }
        /// <summary>The share of the CFG rescale of the predicted x0 (0 for none).</summary>
        public float Rescale { get; }
        /// <summary>
        /// The times t (1 is noise) at which guidance applies, both ends included. Double, as blip3d compares them: a
        /// time of the grid can fall on an end, for example 0.6000000000000001 for 6 steps with a shift of 3.
        /// </summary>
        public (double Start, double End) Interval { get; }
        /// <summary>The time shift: t' = r t / (1 + (r - 1) t) on a uniform grid from 1 to 0.</summary>
        public float RescaleT { get; }

        public StageParams(int steps, float cfg, float rescale, (double, double) interval, float rescaleT) {
            Steps = steps;
            Cfg = cfg;
            Rescale = rescale;
            Interval = interval;
            RescaleT = rescaleT;
        }

        /// <summary>The sparse structure stage for image input (blip3d's <c>IMAGE_SS</c>).</summary>
        public static StageParams ImageSparseStructure => new(24, 7.5f, 0.7f, (0.6, 1.0), 5f);
        /// <summary>The sparse structure stage for text input (<c>TEXT_SS</c>).</summary>
        public static StageParams TextSparseStructure => new(24, 10f, 0.7f, (0.6, 1.0), 5f);
        /// <summary>The shape stage for text and image input (<c>SHAPE_24</c>).</summary>
        public static StageParams Shape => new(24, 7.5f, 0.5f, (0.6, 1.0), 3f);
        /// <summary>The texture stage for text input (<c>TEXT_TEX</c>): guidance only at the noisiest times.</summary>
        public static StageParams TextTexture => new(24, 3f, 0.7f, (0.9, 1.0), 5f);
        /// <summary>The texture stage for image input (<c>IMAGE_TEX</c>).</summary>
        public static StageParams ImageTexture => new(24, 2f, 0.7f, (0.9, 1.0), 5f);

        /// <summary>The fast sparse structure stage for image input (blip3d's <c>RELEASED_SS</c>): 12 steps.</summary>
        public static StageParams FastImageSparseStructure => new(12, 7.5f, 0.7f, (0.6, 1.0), 5f);
        /// <summary>The fast sparse structure stage for text input: <see cref="TextSparseStructure"/> with 12 steps.</summary>
        public static StageParams FastTextSparseStructure => new(12, 10f, 0.7f, (0.6, 1.0), 5f);
        /// <summary>The fast shape stage for text and image input (<c>RELEASED_SHAPE</c>): 12 steps.</summary>
        public static StageParams FastShape => new(12, 7.5f, 0.5f, (0.6, 1.0), 3f);
        /// <summary>The fast texture stage for text input: <see cref="TextTexture"/> with 12 steps.</summary>
        public static StageParams FastTextTexture => new(12, 3f, 0.7f, (0.9, 1.0), 5f);
        /// <summary>
        /// The fast texture stage for image input: <see cref="ImageTexture"/> with 12 steps. blip3d's own 12 steps
        /// (<c>RELEASED_TEX</c>) have no guidance, and can lose small colored details of the picture.
        /// </summary>
        public static StageParams FastImageTexture => new(12, 2f, 0.7f, (0.9, 1.0), 5f);

        /// <summary>TRELLIS's flow_euler grid: <c>linspace(1, 0, steps + 1)</c>, then the time shift, in float64.</summary>
        public double[] Times() {
            var t = new double[Steps + 1];
            for (int i = 0; i <= Steps; i++) {
                double u = 1.0 - (double)i / Steps;
                t[i] = RescaleT * u / (1 + (RescaleT - 1) * u);
            }
            return t;
        }

        /// <summary>Whether the step at <paramref name="t"/> runs the unconditional pass.</summary>
        public bool Guided(double t) => Cfg != 1f && Interval.Start <= t && t <= Interval.End;
    }

    /// <summary>
    /// How the CFG rescale measures the spread of the predicted x0.
    /// </summary>
    public enum RescaleStd {
        /// <summary>torch's <c>std</c> with Bessel's correction, over each sample: TRELLIS.2's released sampler,
        /// which blip3d uses for the sparse structure stage.</summary>
        Unbiased,
        /// <summary>One population std over all values, sqrt(E[z²] - E[z]²): blip3d's <c>guided</c>, for the
        /// structured latent stages.</summary>
        Population,
    }

    /// <summary>
    /// The Euler step of a rectified flow, with classifier-free guidance and its rescale, on the GPU:
    /// TRELLIS.2's <c>FlowEulerGuidanceIntervalSampler</c> and blip3d's <c>guided</c>.
    /// </summary>
    public sealed class FlowEulerSampler : IDisposable {

        public const float SigmaMin = 1e-5f;

        private readonly BackendType _backend;
        private readonly Dictionary<(int rank, bool guided, RescaleStd std), Worker> _workers = new();

        public FlowEulerSampler(BackendType backend = BackendType.GPUCompute) {
            _backend = backend;
        }

        /// <summary>
        /// One step from <paramref name="t"/> to <paramref name="tPrev"/>.
        /// </summary>
        /// <param name="x">The latent at t, (1, ...). Not changed.</param>
        /// <param name="velocity">(1, ...) the conditional velocity, or (2, ...) the conditional then the
        /// unconditional velocity for a guided step.</param>
        /// <returns>The latent at tPrev, a new tensor that the caller owns.</returns>
        public Tensor<float> Step(Tensor<float> x, Tensor<float> velocity, double t, double tPrev, StageParams p, RescaleStd std) {
            bool guided = velocity.shape[0] == 2;
            var worker = GetWorker(x.shape.rank, guided, std);
            // As torch computes the scalars: in float64, then float32 where they meet a tensor.
            var scalars = new[] {
                (float)(t - tPrev),
                (float)(SigmaMin + (1 - SigmaMin) * t),
                p.Cfg,
                (float)(1 - (double)p.Cfg),
                p.Rescale,
            };
            using var parameters = new Tensor<float>(new TensorShape(scalars.Length), scalars);
            worker.SetInput("x", x);
            worker.SetInput("velocity", velocity);
            worker.SetInput("params", parameters);
            worker.Schedule();
            Tensor next = null;
            worker.CopyOutput("x_prev", ref next);
            return (Tensor<float>)next;
        }

        private Worker GetWorker(int rank, bool guided, RescaleStd std) {
            var key = (rank, guided, std);
            if (!_workers.TryGetValue(key, out var worker)) {
                worker = new Worker(Build(rank, guided, std), _backend);
                _workers[key] = worker;
            }
            return worker;
        }

        private static Model Build(int rank, bool guided, RescaleStd std) {
            var graph = new FunctionalGraph();
            var shape = new int[rank];
            Array.Fill(shape, -1);
            shape[0] = 1;
            var x = graph.AddInput<float>(new DynamicTensorShape(shape), "x");
            shape[0] = guided ? 2 : 1;
            var v = graph.AddInput<float>(new DynamicTensorShape(shape), "velocity");
            var p = graph.AddInput<float>(new DynamicTensorShape(5), "params");
            var dt = p[0..1];
            if (!guided) {
                graph.AddOutput(x - dt * v, "x_prev");
                return graph.Compile();
            }
            var b = p[1..2];
            var a = 1f - SigmaMin;
            var vPos = v[..1];
            var pred = p[2..3] * vPos + p[3..4] * v[1..];
            // CFG rescale: x0 of the guided prediction scaled to the spread of the conditional x0.
            var x0Pos = a * x - b * vPos;
            var x0Cfg = a * x - b * pred;
            var ratio = Std(x0Pos, std) / Std(x0Cfg, std);
            var rescale = p[4..5];
            var x0 = rescale * (x0Cfg * ratio) + (1f - rescale) * x0Cfg;
            var rescaled = (a * x - x0) / b;
            // Without rescale, TRELLIS.2 and blip3d use the guided prediction as it is.
            var useRescale = F.Clamp(F.Ceil(rescale), 0f, 1f);
            pred = useRescale * rescaled + (1f - useRescale) * pred;
            graph.AddOutput(x - dt * pred, "x_prev");
            return graph.Compile();
        }

        /// <summary>The std of all values of z, a tensor of one value.</summary>
        private static FunctionalTensor Std(FunctionalTensor z, RescaleStd std) {
            var flat = z.Reshape(new[] { -1 });
            var mean = F.ReduceMean(flat, 0, keepdim: true);
            if (std == RescaleStd.Population) {
                return F.Sqrt(F.Clamp(F.ReduceMean(flat * flat, 0, keepdim: true) - mean * mean, 0f, float.MaxValue));
            }
            var d = flat - mean;
            var n = F.ReduceSum(F.OnesLike(flat), 0, keepdim: true);
            return F.Sqrt(F.ReduceSum(d * d, 0, keepdim: true) / (n - 1f));
        }

        public void Dispose() {
            foreach (var worker in _workers.Values) {
                worker.Dispose();
            }
            _workers.Clear();
        }
    }
}
