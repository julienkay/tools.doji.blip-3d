using System.Threading.Tasks;
using Doji.Gguf;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The structured latent flow of TRELLIS.2 (<c>SLatFlowModel</c>) of the shape and texture towers: the velocity of
    /// the features of the occupied voxels.
    /// </summary>
    public sealed class StructuredLatentFlow : ModelRunner {

        public TowerConfig Config { get; }

        internal StructuredLatentFlow(GgufFile file, TowerConfig config, BackendType backend)
            : base(TowerGguf.BuildStructuredLatentFlow(file), backend, layersPerFrame: 200) {
            Config = config;
        }

        /// <summary>Reshapes move their buffer instead of copying it, where they are its last reader.</summary>
        protected override ModelOptimizations Optimizations => new ModelOptimizations { ZeroCopyReshape = true };

        /// <param name="x">The features of the voxels, (1, N, channels).</param>
        /// <param name="coords">The (i, j, k) of each voxel as float, (N, 3).</param>
        /// <param name="timestep">The time of the flow times 1000, (1).</param>
        /// <param name="cond">The conditioning tokens, (B, tokens, channels). With the CFG pair (B = 2), the output
        /// holds both velocities.</param>
        /// <returns>The velocity, (B, N, channels). The worker owns it, and the next run overwrites it.</returns>
        public async Task<Tensor<float>> ExecuteAsync(Tensor<float> x, Tensor<float> coords, Tensor<float> timestep,
            Tensor<float> cond, bool sync = false) {
            SetInput("x", x);
            SetInput("coords", coords);
            SetInput("t", timestep);
            SetInput("cond", cond);
            await RunAsync(sync);
            return Worker.PeekOutput("velocity") as Tensor<float>;
        }
    }
}
