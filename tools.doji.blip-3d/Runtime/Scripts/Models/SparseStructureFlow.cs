using System.Threading.Tasks;
using Doji.Gguf;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The sparse structure flow of TRELLIS.2 (<c>SparseStructureFlowModel</c>): the velocity of the dense latent
    /// grid (8 × 16³) that the sparse structure decoder turns into the occupied voxels.
    /// </summary>
    public sealed class SparseStructureFlow : ModelRunner {

        public TowerConfig Config { get; }

        internal SparseStructureFlow(GgufFile file, TowerConfig config, BackendType backend)
            : base(TowerGguf.BuildSparseStructureFlow(file), backend, layersPerFrame: 200) {
            Config = config;
        }

        /// <summary>Reshapes move their buffer instead of copying it, where they are its last reader.</summary>
        protected override ModelOptimizations Optimizations => new ModelOptimizations { ZeroCopyReshape = true, IntegerAttention = Tower.IntegerAttention };

        /// <param name="x">The latent, (1, channels, r, r, r).</param>
        /// <param name="timestep">The time of the flow times 1000, (1).</param>
        /// <param name="cond">The conditioning tokens, (B, tokens, channels). With the CFG pair (B = 2), the output
        /// holds both velocities.</param>
        /// <returns>The velocity, (B, channels, r, r, r). The worker owns it, and the next run overwrites it.</returns>
        public async Task<Tensor<float>> ExecuteAsync(Tensor<float> x, Tensor<float> timestep, Tensor<float> cond, bool sync = false) {
            SetInput("x", x);
            SetInput("t", timestep);
            SetInput("cond", cond);
            await RunAsync(sync);
            return Worker.PeekOutput("velocity") as Tensor<float>;
        }

        /// <summary>Times each layer type of one run on these inputs (see <see cref="ModelRunner.ProfileLayers"/>).</summary>
        internal System.Collections.Generic.List<(string Layer, double Milliseconds, int Count)> Profile(
            Tensor<float> x, Tensor<float> timestep, Tensor<float> cond) {
            SetInput("x", x);
            SetInput("t", timestep);
            SetInput("cond", cond);
            return ProfileLayers();
        }
    }
}
