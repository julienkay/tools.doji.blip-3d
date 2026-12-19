using System;
using System.Threading;
using System.Threading.Tasks;
using Doji.AI.ModelHub;
using Doji.Downloads;
using Doji.Gguf;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// TRELLIS.2's texture decoder: the texture latent on the voxels of a coarse grid (32³, or 64³) to the PBR attributes
    /// of the voxels of the fine grid of the <see cref="ShapeDecoder"/> (512³, or 1024³): base color, metallic, roughness
    /// and alpha.
    /// </summary>
    /// <remarks>
    /// The decoder has the levels of the shape decoder (see <see cref="SparseDecoderGguf"/>), but does not predict which
    /// voxels each level splits into: it takes the subdivisions of the shape decoder for the same voxels, as blip3d's
    /// <c>decode</c> passes <c>guide_subs</c>. So its output voxels are those of the shape decoder, in the same order.
    /// </remarks>
    public sealed class TextureDecoder : IDisposable {

        /// <inheritdoc cref="ShapeDecoder.Resolution"/>
        public int Resolution => _decoder.Config.Resolution;

        /// <inheritdoc cref="ShapeDecoder.LatentResolution"/>
        public int LatentResolution => _decoder.Config.LevelResolution(0);

        internal SparseDecoder Levels => _decoder;

        public BackendType Backend { get; }

        private readonly SparseDecoder _decoder;

        private TextureDecoder(GgufFile file, BackendType backend) {
            if (file.Architecture != SparseDecoderGguf.TextureArchitecture) {
                throw new ArgumentException($"{file.Path} holds no TRELLIS.2 texture decoder (general.architecture is {file.Architecture ?? "missing"}).");
            }
            Backend = backend;
            _decoder = new SparseDecoder(file, backend);
        }

        /// <summary>Opens the decoder in the GGUF file at <paramref name="path"/>.</summary>
        public static TextureDecoder FromGguf(string path, BackendType backend = BackendType.GPUCompute) {
            return new TextureDecoder(GgufFile.Open(path), backend);
        }

        /// <summary>
        /// Opens the decoder from a GGUF file of a Hugging Face repository that AI Model Hub has already downloaded.
        /// </summary>
        public static TextureDecoder FromSingleFile(string modelId, string ggufFile, BackendType backend = BackendType.GPUCompute) {
            return FromGguf(Hub.GetFilePath(modelId, ggufFile), backend);
        }

        /// <summary>
        /// Opens the decoder from a GGUF file of a Hugging Face repository through AI Model Hub, which downloads it the
        /// first time.
        /// </summary>
        public static async Task<TextureDecoder> FromSingleFileAsync(string modelId, string ggufFile,
            BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null,
            CancellationToken cancellationToken = default) {
            string path = await Hub.GetFilePathAsync(modelId, ggufFile, progress, cancellationToken);
            return FromGguf(path, backend);
        }

        /// <summary>
        /// Decodes the texture latent of the voxels <paramref name="voxels"/> on the voxels of
        /// <paramref name="shape"/>.
        /// </summary>
        /// <param name="latent">The normalized texture latent of the flow, (N, latent channels) or (1, N, latent
        /// channels), with one row per voxel of <paramref name="voxels"/>.</param>
        /// <param name="voxels">The voxels of the latent.</param>
        /// <param name="shape">The output of the <see cref="ShapeDecoder"/> for the same voxels.</param>
        public async Task<TextureVoxels> DecodeAsync(Tensor<float> latent, VoxelGrid voxels, ShapeVoxels shape, bool sync = false) {
            if (shape.Subdivisions == null) {
                throw new ArgumentException("The shape voxels hold no subdivisions: decode them with a ShapeDecoder.", nameof(shape));
            }
            var config = _decoder.Config;
            var coords = ShapeDecoder.Coords(voxels, config, latent);
            int resolution = ShapeDecoder.OutputResolution(voxels, config);
            if (shape.Resolution != resolution) {
                throw new ArgumentException($"The shape voxels are on a {shape.Resolution}³ grid, those of the latent on a {resolution}³ grid.", nameof(shape));
            }
            var (outCoords, features) = await _decoder.DecodeAsync(latent, coords, shape.Subdivisions, null, sync);
            return new TextureVoxels(resolution, outCoords, features, config.OutChannels);
        }

        /// <summary>Frees the GPU memory of the decoder. The next decode uploads the weights again.</summary>
        public void Unload() => _decoder.Unload();

        public void Dispose() => _decoder.Dispose();
    }

    /// <summary>
    /// The output of the <see cref="TextureDecoder"/>: the voxels of the <see cref="ShapeVoxels"/> it followed, in the
    /// same order, and for each its PBR attributes as blip3d's <c>PBR_LAYOUT</c>: base color (3), metallic, roughness
    /// and alpha, about 0 to 1 (the decoder does not clamp them).
    /// </summary>
    public sealed class TextureVoxels {

        public int Resolution { get; }

        /// <summary>The (x, y, z) of each voxel.</summary>
        public int[] Coords { get; }

        /// <summary>The attributes of each voxel, row by row.</summary>
        public float[] Features { get; }

        public int Channels { get; }

        public int Count => Coords.Length / 3;

        public TextureVoxels(int resolution, int[] coords, float[] features, int channels) {
            Resolution = resolution;
            Coords = coords;
            Features = features;
            Channels = channels;
        }
    }
}
