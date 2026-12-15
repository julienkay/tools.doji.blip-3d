using System;
using System.Collections.Generic;
using System.Threading.Tasks;
using Doji.Gguf;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The voxels that a shape decoder made at each level after the first: the input of <see cref="TextureDecoder"/>,
    /// which splits its voxels in the same way.
    /// </summary>
    public sealed class Subdivisions {

        /// <summary>The (x, y, z) of the voxels of each level after the first.</summary>
        internal readonly List<int[]> Coords = new List<int[]>();

        /// <summary>For each level after the first: parent voxel * 8 + child, for each of its voxels.</summary>
        internal readonly List<int[]> Index = new List<int[]>();

        /// <summary>The number of voxels of the first level.</summary>
        internal int Voxels;

        /// <summary>The number of voxels of each level after the first.</summary>
        public IReadOnlyList<int> Counts {
            get {
                var counts = new int[Index.Count];
                for (int i = 0; i < counts.Length; i++) {
                    counts[i] = Index[i].Length;
                }
                return counts;
            }
        }
    }

    /// <summary>
    /// The levels of a TRELLIS.2 sparse U-Net decoder (see <see cref="SparseDecoderGguf"/>), run one after the other.
    /// Between two levels the CPU makes the voxels of the next level, in the order of TRELLIS.2's
    /// <c>SparseChannel2Spatial</c>: by parent voxel, then by child.
    /// </summary>
    internal sealed class SparseDecoder : IDisposable {

        public SparseDecoderGguf.Config Config { get; }

        private readonly Level[] _levels;

        public SparseDecoder(GgufFile file, BackendType backend) {
            Config = SparseDecoderGguf.ReadConfig(file);
            _levels = new Level[Config.Levels];
            for (int i = 0; i < _levels.Length; i++) {
                bool last = i == _levels.Length - 1;
                _levels[i] = new Level(SparseDecoderGguf.BuildLevel(file, Config, i), backend,
                    last ? 1 : Config.PredictsSubdivision ? 3 : 2);
            }
        }

        /// <summary>
        /// Decodes <paramref name="latent"/> on the voxels <paramref name="coords"/> of the first level.
        /// </summary>
        /// <param name="latent">The normalized latent, with Count x latent channels values. Its shape is restored after
        /// the run.</param>
        /// <param name="coords">The (x, y, z) of the voxels of the first level.</param>
        /// <param name="guide">The subdivisions to follow, for a decoder that does not predict them; null for one that
        /// does.</param>
        /// <param name="made">For a decoder that predicts its subdivisions: gets them.</param>
        /// <returns>The voxels of the last level and the output channels of each.</returns>
        public async Task<(int[] coords, float[] features)> DecodeAsync(Tensor<float> latent, int[] coords, Subdivisions guide,
            Subdivisions made, bool sync) {
            int count = coords.Length / 3;
            if (Config.PredictsSubdivision == (guide != null)) {
                throw new ArgumentException(Config.PredictsSubdivision
                    ? "The shape decoder predicts its subdivisions." : "The texture decoder needs the subdivisions of the shape decoder.");
            }
            if (guide != null && (guide.Voxels != count || guide.Index.Count != Config.Levels - 1)) {
                throw new ArgumentException($"The subdivisions are of {guide.Voxels} voxels and {guide.Index.Count + 1} levels, " +
                    $"not of {count} voxels and {Config.Levels} levels.");
            }
            if (made != null) {
                made.Voxels = count;
                made.Coords.Clear();
                made.Index.Clear();
            }
            if (count == 0) {
                return (coords, Array.Empty<float>());
            }

            // The graph takes (N, channels); the shape goes back after the run.
            var latentShape = latent.shape;
            latent.Reshape(new TensorShape(count, Config.LatentChannels));
            using var coordsTensor = new Tensor<int>(new TensorShape(count, 3), coords);
            var level = _levels[0];
            level.SetInput("latent", latent);
            level.SetInput("coords", coordsTensor);
            Tensor[] outputs = null;
            try {
                for (int i = 0; ; i++) {
                    var next = await level.RunAndTakeAsync(sync);
                    DisposeAll(outputs);
                    outputs = next;
                    if (i == _levels.Length - 1) {
                        using var values = sync ? (outputs[0] as Tensor<float>).ReadbackAndClone()
                            : await (outputs[0] as Tensor<float>).ReadbackAndCloneAsync();
                        return (coords, values.DownloadToArray());
                    }
                    int[] index;
                    if (guide == null) {
                        float[] logits;
                        using (var readback = sync ? (outputs[0] as Tensor<float>).ReadbackAndClone()
                                   : await (outputs[0] as Tensor<float>).ReadbackAndCloneAsync()) {
                            logits = readback.DownloadToArray();
                        }
                        (coords, index) = Subdivide(coords, logits);
                        made?.Coords.Add(coords);
                        made?.Index.Add(index);
                    } else {
                        coords = guide.Coords[i];
                        index = guide.Index[i];
                    }
                    if (index.Length == 0) {
                        return (Array.Empty<int>(), Array.Empty<float>());
                    }
                    var parent = outputs[^2];
                    var skip = outputs[^1];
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
                DisposeAll(outputs);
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

        private static void DisposeAll(Tensor[] tensors) {
            if (tensors == null) {
                return;
            }
            foreach (var t in tensors) {
                t?.Dispose();
            }
        }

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

            private readonly int _outputs;

            /// <summary>Input tensors that the decoder made for this level, disposed after its run.</summary>
            public readonly List<Tensor> Owned = new List<Tensor>();

            public Level(ModelFile file, BackendType backend, int outputs) : base(file, backend, layersPerFrame: 50) {
                _outputs = outputs;
            }

            protected override ModelOptimizations Optimizations => new ModelOptimizations { ZeroCopyReshape = true };

            public new void SetInput(string name, Tensor input) => base.SetInput(name, input);

            /// <summary>Runs the level and takes its outputs in the order of <see cref="SparseDecoderGguf.BuildLevel"/>.
            /// The caller owns them.</summary>
            public async Task<Tensor[]> RunAndTakeAsync(bool sync) {
                await RunAsync(sync);
                var outputs = new Tensor[_outputs];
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
}
