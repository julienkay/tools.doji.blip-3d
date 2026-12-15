using System;
using System.Threading;
using System.Threading.Tasks;
using Doji.AI.ModelHub;
using Doji.Downloads;
using Doji.Gguf;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// TRELLIS.2's shape decoder: the shape latent on the voxels of a coarse grid (32³) to the dual vertices, edge
    /// flags and split weights of the voxels of a fine grid (512³), which <see cref="FlexibleDualGrid"/> turns into a
    /// mesh.
    /// </summary>
    /// <remarks>
    /// One graph per resolution level (see <see cref="SparseDecoderGguf"/>). Between two levels the CPU reads the
    /// predicted subdivision of each voxel and makes the voxels of the next level, in the order of TRELLIS.2's
    /// <c>SparseChannel2Spatial</c>: by parent voxel, then by child. The output keeps these subdivisions for the
    /// <see cref="TextureDecoder"/>.
    /// </remarks>
    public sealed class ShapeDecoder : IDisposable {

        /// <summary>The side of the grid of the output voxels.</summary>
        public int Resolution => _decoder.Config.Resolution;

        /// <summary>The side of the grid of the latent's voxels.</summary>
        public int LatentResolution => _decoder.Config.LevelResolution(0);

        /// <summary>The range of the dual vertices around their voxel.</summary>
        public float VoxelMargin => _decoder.Config.VoxelMargin;

        public BackendType Backend { get; }

        private readonly SparseDecoder _decoder;

        private ShapeDecoder(GgufFile file, BackendType backend) {
            if (file.Architecture != SparseDecoderGguf.ShapeArchitecture) {
                throw new ArgumentException($"{file.Path} holds no TRELLIS.2 shape decoder (general.architecture is {file.Architecture ?? "missing"}).");
            }
            Backend = backend;
            _decoder = new SparseDecoder(file, backend);
        }

        /// <summary>Opens the decoder in the GGUF file at <paramref name="path"/>.</summary>
        public static ShapeDecoder FromGguf(string path, BackendType backend = BackendType.GPUCompute) {
            return new ShapeDecoder(GgufFile.Open(path), backend);
        }

        /// <summary>
        /// Opens the decoder from a GGUF file of a Hugging Face repository that AI Model Hub has already downloaded.
        /// </summary>
        public static ShapeDecoder FromSingleFile(string modelId, string ggufFile, BackendType backend = BackendType.GPUCompute) {
            return FromGguf(Hub.GetFilePath(modelId, ggufFile), backend);
        }

        /// <summary>
        /// Opens the decoder from a GGUF file of a Hugging Face repository through AI Model Hub, which downloads it the
        /// first time.
        /// </summary>
        public static async Task<ShapeDecoder> FromSingleFileAsync(string modelId, string ggufFile,
            BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null,
            CancellationToken cancellationToken = default) {
            string path = await Hub.GetFilePathAsync(modelId, ggufFile, progress, cancellationToken);
            return FromGguf(path, backend);
        }

        /// <summary>
        /// Decodes the shape latent of the voxels <paramref name="voxels"/>.
        /// </summary>
        /// <param name="latent">The normalized shape latent of the flow, (N, latent channels) or (1, N, latent
        /// channels), with one row per voxel of <paramref name="voxels"/>.</param>
        /// <param name="voxels">The voxels of the latent, on a grid of <see cref="LatentResolution"/>.</param>
        public async Task<ShapeVoxels> DecodeAsync(Tensor<float> latent, VoxelGrid voxels, bool sync = false) {
            var config = _decoder.Config;
            var coords = Coords(voxels, LatentResolution, latent, config.LatentChannels);
            var subdivisions = new Subdivisions();
            var (outCoords, features) = await _decoder.DecodeAsync(latent, coords, null, subdivisions, sync);
            return new ShapeVoxels(Resolution, VoxelMargin, outCoords, features, config.OutChannels, subdivisions);
        }

        /// <summary>The (x, y, z) of each voxel of <paramref name="voxels"/>, after checks of the latent.</summary>
        internal static int[] Coords(VoxelGrid voxels, int resolution, Tensor<float> latent, int channels) {
            if (voxels.Resolution != resolution) {
                throw new ArgumentException($"The decoder decodes voxels of a {resolution}³ grid, not of a {voxels.Resolution}³ grid.");
            }
            int count = voxels.Count;
            if (latent.shape.length != count * channels) {
                throw new ArgumentException($"The latent {latent.shape} does not hold {channels} channels for {count} voxels.");
            }
            var coords = new int[count * 3];
            for (int n = 0; n < count; n++) {
                var c = voxels.Cells[n];
                coords[3 * n] = c.x;
                coords[3 * n + 1] = c.y;
                coords[3 * n + 2] = c.z;
            }
            return coords;
        }

        /// <inheritdoc cref="SparseDecoder.Subdivide"/>
        internal static (int[] coords, int[] index) Subdivide(int[] coords, float[] logits) => SparseDecoder.Subdivide(coords, logits);

        /// <summary>Frees the GPU memory of the decoder. The next decode uploads the weights again.</summary>
        public void Unload() => _decoder.Unload();

        public void Dispose() => _decoder.Dispose();
    }

    /// <summary>
    /// The output of the <see cref="ShapeDecoder"/>: voxels of a grid of <see cref="Resolution"/> and, for each, the
    /// decoder's raw output: the dual vertex (3 logits), the flags of its 3 edges (3 logits) and the split weight
    /// (1 value before softplus).
    /// </summary>
    public sealed class ShapeVoxels {

        public int Resolution { get; }
        public float VoxelMargin { get; }

        /// <summary>The (x, y, z) of each voxel.</summary>
        public int[] Coords { get; }

        /// <summary>The output channels of each voxel, row by row.</summary>
        public float[] Features { get; }

        public int Channels { get; }

        public int Count => Coords.Length / 3;

        /// <summary>The voxels of each level of the decoder, which the <see cref="TextureDecoder"/> follows.</summary>
        public Subdivisions Subdivisions { get; }

        public ShapeVoxels(int resolution, float voxelMargin, int[] coords, float[] features, int channels,
            Subdivisions subdivisions = null) {
            Resolution = resolution;
            VoxelMargin = voxelMargin;
            Coords = coords;
            Features = features;
            Channels = channels;
            Subdivisions = subdivisions;
        }
    }
}
