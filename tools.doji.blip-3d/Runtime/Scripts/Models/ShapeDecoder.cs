using System;
using System.Collections.Generic;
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
    /// One graph per resolution level (see <see cref="ShapeDecoderGguf"/>). Between two levels the CPU reads the
    /// predicted subdivision of each voxel and makes the voxels of the next level, in the order of TRELLIS.2's
    /// <c>SparseChannel2Spatial</c>: by parent voxel, then by child.
    /// </remarks>
    public sealed class ShapeDecoder : IDisposable {

        /// <summary>The side of the grid of the output voxels.</summary>
        public int Resolution => _config.Resolution;

        /// <summary>The side of the grid of the latent's voxels.</summary>
        public int LatentResolution => _config.LevelResolution(0);

        /// <summary>The range of the dual vertices around their voxel.</summary>
        public float VoxelMargin => _config.VoxelMargin;

        public BackendType Backend { get; }

        private readonly ShapeDecoderGguf.Config _config;
        private readonly Level[] _levels;

        private ShapeDecoder(GgufFile file, BackendType backend) {
            Backend = backend;
            _config = ShapeDecoderGguf.ReadConfig(file);
            _levels = new Level[_config.Levels];
            for (int i = 0; i < _levels.Length; i++) {
                _levels[i] = new Level(ShapeDecoderGguf.BuildLevel(file, _config, i), backend, i == _levels.Length - 1);
            }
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
        /// <param name="subdivisions">If not null, gets the number of voxels of each level after the first.</param>
        public async Task<ShapeVoxels> DecodeAsync(Tensor<float> latent, VoxelGrid voxels, bool sync = false,
            List<int> subdivisions = null) {
            if (voxels.Resolution != LatentResolution) {
                throw new ArgumentException($"The decoder decodes voxels of a {LatentResolution}³ grid, not of a {voxels.Resolution}³ grid.");
            }
            int count = voxels.Count;
            if (latent.shape.length != count * _config.LatentChannels) {
                throw new ArgumentException($"The latent {latent.shape} does not hold {_config.LatentChannels} channels for {count} voxels.");
            }
            var coords = new int[count * 3];
            for (int n = 0; n < count; n++) {
                var c = voxels.Cells[n];
                coords[3 * n] = c.x;
                coords[3 * n + 1] = c.y;
                coords[3 * n + 2] = c.z;
            }
            if (count == 0) {
                return new ShapeVoxels(Resolution, VoxelMargin, coords, Array.Empty<float>(), _config.OutChannels);
            }

            // The graph takes (N, channels); the shape goes back after the run.
            var latentShape = latent.shape;
            latent.Reshape(new TensorShape(count, _config.LatentChannels));
            using var coordsTensor = new Tensor<int>(new TensorShape(count, 3), coords);
            var level = _levels[0];
            level.SetInput("latent", latent);
            level.SetInput("coords", coordsTensor);
            Tensor<float> subdiv = null, parent = null, skip = null;
            try {
                for (int i = 0; ; i++) {
                    var outputs = await level.RunAndTakeAsync(sync);
                    DisposeAll(subdiv, parent, skip);
                    if (i == _levels.Length - 1) {
                        using var result = outputs[0] as Tensor<float>;
                        using var values = sync ? result.ReadbackAndClone() : await result.ReadbackAndCloneAsync();
                        return new ShapeVoxels(Resolution, VoxelMargin, coords, values.DownloadToArray(), _config.OutChannels);
                    }
                    subdiv = outputs[0] as Tensor<float>;
                    parent = outputs[1] as Tensor<float>;
                    skip = outputs[2] as Tensor<float>;
                    float[] logits;
                    using (var readback = sync ? subdiv.ReadbackAndClone() : await subdiv.ReadbackAndCloneAsync()) {
                        logits = readback.DownloadToArray();
                    }
                    var (children, index) = Subdivide(coords, logits);
                    subdivisions?.Add(index.Length);
                    if (index.Length == 0) {
                        return new ShapeVoxels(Resolution, VoxelMargin, Array.Empty<int>(), Array.Empty<float>(), _config.OutChannels);
                    }
                    coords = children;
                    level = _levels[i + 1];
                    // The level keeps the tensors it gets until its run: they are disposed after it.
                    var indexTensor = new Tensor<int>(new TensorShape(index.Length), index);
                    var coordsOfChildren = new Tensor<int>(new TensorShape(index.Length, 3), coords);
                    level.SetInput("parent", parent);
                    level.SetInput("skip", skip);
                    level.SetInput("index", indexTensor);
                    level.SetInput("coords", coordsOfChildren);
                    level.Owned.Add(indexTensor);
                    level.Owned.Add(coordsOfChildren);
                }
            } finally {
                latent.Reshape(latentShape);
                DisposeAll(subdiv, parent, skip);
                foreach (var l in _levels) {
                    l.DisposeOwned();
                }
            }
        }

        /// <summary>
        /// The voxels of the next level: for each voxel in order, the children of its 2 x 2 x 2 cell with a logit
        /// above 0, child s at offset (s &amp; 1, s &gt;&gt; 1 &amp; 1, s &gt;&gt; 2 &amp; 1). Also the index parent * 8 + s
        /// of each child, which picks its channels from the output of the split.
        /// </summary>
        internal static (int[] coords, int[] index) Subdivide(int[] coords, float[] logits) {
            int count = coords.Length / 3, children = 0;
            for (int i = 0; i < count * 8; i++) {
                if (logits[i] > 0) {
                    children++;
                }
            }
            var next = new int[children * 3];
            var index = new int[children];
            int m = 0;
            for (int n = 0; n < count; n++) {
                for (int s = 0; s < 8; s++) {
                    if (logits[n * 8 + s] > 0) {
                        next[3 * m] = 2 * coords[3 * n] + (s & 1);
                        next[3 * m + 1] = 2 * coords[3 * n + 1] + (s >> 1 & 1);
                        next[3 * m + 2] = 2 * coords[3 * n + 2] + (s >> 2 & 1);
                        index[m++] = n * 8 + s;
                    }
                }
            }
            return (next, index);
        }

        private static void DisposeAll(params Tensor[] tensors) {
            foreach (var t in tensors) {
                t?.Dispose();
            }
        }

        /// <summary>Frees the GPU memory of the decoder. The next decode uploads the weights again.</summary>
        public void Unload() {
            foreach (var level in _levels) {
                level.Unload();
            }
        }

        public void Dispose() {
            foreach (var level in _levels) {
                level.Dispose();
            }
        }

        /// <summary>The graph of one level.</summary>
        private sealed class Level : ModelRunner {

            private readonly bool _last;

            /// <summary>Input tensors that the decoder made for this level, disposed after its run.</summary>
            public readonly List<Tensor> Owned = new List<Tensor>();

            public Level(ModelFile file, BackendType backend, bool last) : base(file, backend, layersPerFrame: 50) {
                _last = last;
            }

            protected override ModelOptimizations Optimizations => new ModelOptimizations { ZeroCopyReshape = true };

            public new void SetInput(string name, Tensor input) => base.SetInput(name, input);

            /// <summary>Runs the level and takes its outputs: <c>out</c> for the last level, else <c>subdiv</c>,
            /// <c>parent</c> and <c>skip</c>. The caller owns them.</summary>
            public async Task<Tensor[]> RunAndTakeAsync(bool sync) {
                await RunAsync(sync);
                var outputs = new Tensor[_last ? 1 : 3];
                for (int i = 0; i < outputs.Length; i++) {
                    outputs[i] = Worker.TakeOutput(i);
                }
                return outputs;
            }

            public void DisposeOwned() {
                foreach (var t in Owned) {
                    t.Dispose();
                }
                Owned.Clear();
            }
        }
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

        public ShapeVoxels(int resolution, float voxelMargin, int[] coords, float[] features, int channels) {
            Resolution = resolution;
            VoxelMargin = voxelMargin;
            Coords = coords;
            Features = features;
            Channels = channels;
        }
    }
}
