using System;
using System.Threading;
using System.Threading.Tasks;
using Doji.AI.ModelHub;
using Doji.Downloads;
using Doji.Gguf;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// TRELLIS.2's shape decoder: the shape latent on the voxels of a coarse grid (32³, or 64³) to the dual vertices,
    /// edge flags and split weights of the voxels of a grid 16 times as fine (512³, or 1024³), which
    /// <see cref="FlexibleDualGrid"/> turns into a mesh.
    /// </summary>
    /// <remarks>
    /// One graph per resolution level (see <see cref="SparseDecoderGguf"/>). Between two levels the CPU reads the
    /// predicted subdivision of each voxel and makes the voxels of the next level, in the order of TRELLIS.2's
    /// <c>SparseChannel2Spatial</c>: by parent voxel, then by child. The output keeps these subdivisions for the
    /// <see cref="TextureDecoder"/>.
    /// </remarks>
    public sealed class ShapeDecoder : IDisposable {

        /// <summary>The side of the grid of the output voxels for a latent on a grid of
        /// <see cref="LatentResolution"/>.</summary>
        public int Resolution => _decoder.Config.Resolution;

        /// <summary>The side of the grid of the latent's voxels that the decoder is made for. It also decodes a latent on
        /// another grid, such as the 64³ one of the 1024³ cascade, to an output grid that grows with it, up to
        /// 1024³.</summary>
        public int LatentResolution => _decoder.Config.LevelResolution(0);

        internal SparseDecoder Levels => _decoder;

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
        /// <param name="voxels">The voxels of the latent.</param>
        public async Task<ShapeVoxels> DecodeAsync(Tensor<float> latent, VoxelGrid voxels, bool sync = false) {
            var config = _decoder.Config;
            var coords = Coords(voxels, config, latent);
            var subdivisions = new Subdivisions();
            var (outCoords, features) = await _decoder.DecodeAsync(latent, coords, null, subdivisions, sync);
            return new ShapeVoxels(OutputResolution(voxels, config), VoxelMargin, outCoords, features, config.OutChannels, subdivisions);
        }

        /// <summary>
        /// The voxels of the second shape stage of the 1024³ cascade, from the shape latent of the first one: those of a
        /// grid twice as fine as that of <paramref name="voxels"/> that the decoded surface passes through. blip3d's
        /// <c>upsample_shape_coords</c>.
        /// </summary>
        /// <param name="latent">The normalized shape latent of the first stage, as in <see cref="DecodeAsync"/>.</param>
        /// <param name="voxels">The voxels of the latent.</param>
        public async Task<VoxelGrid> UpsampleAsync(Tensor<float> latent, VoxelGrid voxels, bool sync = false) {
            var config = _decoder.Config;
            var coords = await _decoder.UpsampleAsync(latent, Coords(voxels, config, latent), sync);
            int fine = 2 * voxels.Resolution, cell = OutputResolution(voxels, config) / fine;
            var occupied = new bool[fine * fine * fine];
            for (int n = 0; n < coords.Length; n += 3) {
                occupied[(coords[n] / cell * fine + coords[n + 1] / cell) * fine + coords[n + 2] / cell] = true;
            }
            return new VoxelGrid(fine, occupied);
        }

        /// <summary>The side of the grid that a decoder makes from the latent of <paramref name="voxels"/>.</summary>
        internal static int OutputResolution(VoxelGrid voxels, SparseDecoderGguf.Config config) => voxels.Resolution << (config.Levels - 1);

        /// <summary>The (x, y, z) of each voxel of <paramref name="voxels"/>, after checks of the latent.</summary>
        internal static int[] Coords(VoxelGrid voxels, SparseDecoderGguf.Config config, Tensor<float> latent) {
            if (OutputResolution(voxels, config) > SparseDecoderGguf.MaxResolution) {
                throw new ArgumentException($"The decoder decodes voxels of a grid of at most " +
                    $"{SparseDecoderGguf.MaxResolution >> (config.Levels - 1)}³, not of a {voxels.Resolution}³ grid.");
            }
            int count = voxels.Count, channels = config.LatentChannels;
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
