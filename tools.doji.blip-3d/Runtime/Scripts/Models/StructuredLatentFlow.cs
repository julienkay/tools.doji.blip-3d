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
        protected override ModelOptimizations Optimizations => new ModelOptimizations { ZeroCopyReshape = true, IntegerAttention = Tower.IntegerAttention };

        /// <param name="x">The features of the voxels, (1, N, channels).</param>
        /// <param name="coords">The (i, j, k) of each voxel as float, (N, 3).</param>
        /// <param name="timestep">The time of the flow times 1000, (1).</param>
        /// <param name="cond">The conditioning tokens, (B, tokens, channels). With the CFG pair (B = 2), the output
        /// holds both velocities.</param>
        /// <param name="shape">For the texture flow only: the normalized shape latent of the voxels, (1, N, shape
        /// channels), which the flow reads after <paramref name="x"/>.</param>
        /// <returns>The velocity, (B, N, channels). The worker owns it, and the next run overwrites it.</returns>
        public async Task<Tensor<float>> ExecuteAsync(Tensor<float> x, Tensor<float> coords, Tensor<float> timestep,
            Tensor<float> cond, Tensor<float> shape = null, bool sync = false) {
            if ((Config.Kind == TowerKind.Texture) != (shape != null)) {
                throw new System.ArgumentException(Config.Kind == TowerKind.Texture
                    ? "The texture flow needs the shape latent." : $"The {Config.Kind} flow takes no shape latent.", nameof(shape));
            }
            SetInputs(x, coords, timestep, cond, shape);
            await RunAsync(sync);
            return Worker.PeekOutput("velocity") as Tensor<float>;
        }

        private void SetInputs(Tensor<float> x, Tensor<float> coords, Tensor<float> timestep, Tensor<float> cond, Tensor<float> shape) {
            SetInput("x", x);
            if (shape != null) {
                SetInput("shape", shape);
            }
            SetInput("coords", coords);
            SetInput("t", timestep);
            SetInput("cond", cond);
        }

        /// <summary>Times each layer type of one run on the inputs of the last <see cref="ExecuteAsync"/> (see
        /// <see cref="ModelRunner.ProfileLayers"/>).</summary>
        internal System.Collections.Generic.List<(string Layer, double Milliseconds, int Count)> Profile() => ProfileLayers();

        /// <summary><see cref="Profile()"/> on these inputs. Each layer is its own submission, so a size that was never run
        /// before is safe to try.</summary>
        internal System.Collections.Generic.List<(string Layer, double Milliseconds, int Count)> Profile(Tensor<float> x, Tensor<float> coords,
            Tensor<float> timestep, Tensor<float> cond, Tensor<float> shape = null) {
            SetInputs(x, coords, timestep, cond, shape);
            return ProfileLayers();
        }
    }
}
