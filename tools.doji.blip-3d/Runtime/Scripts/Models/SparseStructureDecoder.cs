using System;
using System.Threading;
using System.Threading.Tasks;
using Doji.AI.ModelHub;
using Doji.Downloads;
using Doji.Gguf;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// TRELLIS's sparse structure decoder: the sparse structure latent (1, 8, 16, 16, 16) to occupancy logits at 64³,
    /// and the occupied cells of the 32³ grid that the later stages of the cascade work on.
    /// </summary>
    public sealed class SparseStructureDecoder : ModelRunner {

        /// <summary>The side of the latent grid.</summary>
        public int Resolution { get; }

        /// <summary>The side of the grid of <see cref="DecodeAsync"/>: twice the latent's.</summary>
        public int VoxelResolution => 2 * Resolution;

        private SparseStructureDecoder(GgufFile file, int resolution, BackendType backend)
            : base(DecoderGguf.BuildSparseStructureDecoder(file, resolution), backend, layersPerFrame: 50) {
            Resolution = resolution;
        }

        /// <summary>Reshapes move their buffer instead of copying it, where they are its last reader.</summary>
        protected override ModelOptimizations Optimizations => new ModelOptimizations { ZeroCopyReshape = true };

        /// <summary>Opens the decoder in the GGUF file at <paramref name="path"/>, for a latent of
        /// <paramref name="resolution"/>³ cells.</summary>
        public static SparseStructureDecoder FromGguf(string path, int resolution = 16, BackendType backend = BackendType.GPUCompute) {
            return new SparseStructureDecoder(GgufFile.Open(path), resolution, backend);
        }

        /// <summary>
        /// Opens the decoder from a GGUF file of a Hugging Face repository that AI Model Hub has already downloaded.
        /// </summary>
        public static SparseStructureDecoder FromSingleFile(string modelId, string ggufFile, int resolution = 16,
            BackendType backend = BackendType.GPUCompute) {
            return FromGguf(Hub.GetFilePath(modelId, ggufFile), resolution, backend);
        }

        /// <summary>
        /// Opens the decoder from a GGUF file of a Hugging Face repository through AI Model Hub, which downloads it the
        /// first time.
        /// </summary>
        public static async Task<SparseStructureDecoder> FromSingleFileAsync(string modelId, string ggufFile, int resolution = 16,
            BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null,
            CancellationToken cancellationToken = default) {
            string path = await Hub.GetFilePathAsync(modelId, ggufFile, progress, cancellationToken);
            return FromGguf(path, resolution, backend);
        }

        /// <summary>
        /// Runs the decoder on <paramref name="latent"/> (1, 8, r, r, r).
        /// </summary>
        /// <returns>The occupancy logits (1, 1, 4r, 4r, 4r) and their max pool of 2 (1, 1, 2r, 2r, 2r). The worker owns
        /// both, and the next run overwrites them.</returns>
        public async Task<(Tensor<float> logits, Tensor<float> pooled)> ExecuteAsync(Tensor<float> latent, bool sync = false) {
            SetInput("latent", latent);
            await RunAsync(sync);
            return (Worker.PeekOutput("logits") as Tensor<float>, Worker.PeekOutput("pooled") as Tensor<float>);
        }

        /// <summary>
        /// Decodes <paramref name="latent"/> to the occupied cells of the 2r³ grid, as blip3d's <c>occ_to_coords</c>:
        /// a cell is occupied when any of the 2 x 2 x 2 cells below it has a logit above 0.
        /// </summary>
        public async Task<VoxelGrid> DecodeAsync(Tensor<float> latent, bool sync = false) {
            var (_, pooled) = await ExecuteAsync(latent, sync);
            using var values = sync ? pooled.ReadbackAndClone() : await pooled.ReadbackAndCloneAsync();
            return VoxelGrid.FromLogits(values.DownloadToArray(), VoxelResolution);
        }
    }
}
