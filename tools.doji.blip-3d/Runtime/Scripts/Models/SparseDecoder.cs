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
    /// <remarks>
    /// The number of voxels grows about 4.5 times from level to level, and with it the memory. From the first level whose
    /// tensors would be larger than <see cref="LevelBudget"/>, the decoder runs all remaining levels on one
    /// <see cref="VoxelTile"/> after the other. A tile also holds the voxels around it that its convolutions reach, so the
    /// output is the same.
    /// </remarks>
    internal sealed class SparseDecoder : IDisposable {

        public SparseDecoderGguf.Config Config { get; }

        /// <summary>The largest tensor, in bytes, of a level that runs on all voxels at once. The first level always
        /// does.</summary>
        internal long LevelBudget { get; set; } = 3L << 29;

        /// <summary>About the number of voxels of the last level in a tile, without those around it.</summary>
        internal int TileVoxels { get; set; } = 1000000;

        /// <summary>The voxels that a voxel splits into, about: a surface gives 4 to 5.</summary>
        private const double Growth = 4.5;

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
        public Task<(int[] coords, float[] features)> DecodeAsync(Tensor<float> latent, int[] coords, Subdivisions guide,
            Subdivisions made, bool sync) => RunAsync(latent, coords, guide, made ?? new Subdivisions(), _levels.Length, sync);

        /// <summary>
        /// The voxels of the last level of a decoder that predicts its subdivisions, without their features: TRELLIS.2's
        /// <c>upsample</c>. The last level does not run.
        /// </summary>
        public async Task<int[]> UpsampleAsync(Tensor<float> latent, int[] coords, bool sync) =>
            (await RunAsync(latent, coords, null, new Subdivisions(), _levels.Length - 1, sync)).coords;

        /// <summary>Runs the first <paramref name="levels"/> levels. Without the last one there are no features.</summary>
        private async Task<(int[] coords, float[] features)> RunAsync(Tensor<float> latent, int[] coords, Subdivisions guide,
            Subdivisions made, int levels, bool sync) {
            int count = coords.Length / 3;
            if (Config.PredictsSubdivision == (guide != null)) {
                throw new ArgumentException(Config.PredictsSubdivision
                    ? "The shape decoder predicts its subdivisions." : "The texture decoder needs the subdivisions of the shape decoder.");
            }
            if (guide != null && (guide.Voxels != count || guide.Index.Count != Config.Levels - 1)) {
                throw new ArgumentException($"The subdivisions are of {guide.Voxels} voxels and {guide.Index.Count + 1} levels, " +
                    $"not of {count} voxels and {Config.Levels} levels.");
            }
            made.Voxels = count;
            made.Coords.Clear();
            made.Index.Clear();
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
                        return (coords, await DownloadAsync(outputs[0], sync));
                    }
                    int[] index;
                    if (guide == null) {
                        (coords, index) = Subdivide(coords, await DownloadAsync(outputs[0], sync));
                        made.Coords.Add(coords);
                        made.Index.Add(index);
                    } else {
                        coords = guide.Coords[i];
                        index = guide.Index[i];
                    }
                    if (index.Length == 0) {
                        return (Array.Empty<int>(), Array.Empty<float>());
                    }
                    if (i + 1 == levels) {
                        return (coords, Array.Empty<float>());
                    }
                    if (TensorBytes(i + 1, index.Length) > LevelBudget) {
                        // The levels so far are done: their weights and buffers make room for the tiles.
                        for (int l = 0; l <= i; l++) {
                            _levels[l].DisposeOwned();
                            _levels[l].Unload();
                        }
                        return await RunTilesAsync(i + 1, levels, outputs[^2], outputs[^1], coords, index, guide, made, sync);
                    }
                    SetInputs(i + 1, outputs[^2], outputs[^1], coords, index);
                    level = _levels[i + 1];
                }
            } finally {
                latent.Reshape(latentShape);
                DisposeAll(outputs);
                foreach (var l in _levels) {
                    l.DisposeOwned();
                }
            }
        }

        /// <summary>The size of the largest tensor of level <paramref name="level"/> on <paramref name="voxels"/> voxels:
        /// the hidden layer of its blocks or the output that its voxels split into.</summary>
        private long TensorBytes(int level, long voxels) {
            int channels = Config.Channels[level];
            int widest = Config.Blocks[level] > 0 ? 4 * channels : channels;
            if (level < _levels.Length - 1) {
                widest = Math.Max(widest, 8 * Config.Channels[level + 1]);
            }
            return voxels * widest * sizeof(float);
        }

        /// <summary>
        /// Runs the levels from <paramref name="first"/> up to <paramref name="levels"/> tile by tile.
        /// <paramref name="coords"/> and <paramref name="index"/> are the voxels of the first of them, and
        /// <paramref name="parent"/> and <paramref name="skip"/> the outputs of the level before, on all voxels.
        /// </summary>
        private async Task<(int[] coords, float[] features)> RunTilesAsync(int first, int levels, Tensor parent, Tensor skip,
            int[] coords, int[] index, Subdivisions guide, Subdivisions made, bool sync) {
            bool features = levels == _levels.Length;
            int tileVoxels = Math.Max(1, (int)(TileVoxels / Math.Pow(Growth, _levels.Length - 1 - first)));
            var tiles = VoxelTile.Split(coords, tileVoxels, VoxelTile.Margin(Config.Blocks, first, levels));
            // The level of the last voxels: the last that runs, or without it, the one that the levels lead to.
            int last = _levels.Length - 1;
            var merger = guide == null ? new TileMerger(coords, last - first) : null;
            var children = guide != null ? new int[last + 1][] : null;
            for (int l = first + 1; guide != null && l <= last; l++) {
                children[l] = FirstChildren(guide.Index[l - 1], guide.Index[l - 2].Length);
            }
            float[] output = guide != null ? new float[(long)guide.Index[last - 1].Length * Config.OutChannels] : null;
            foreach (var tile in tiles) {
                var tileCoords = Pick(coords, tile.Voxels, 3);
                var tileIndex = Pick(index, tile.Voxels, 1);
                // With a guide: the place of each voxel of the tile among all voxels of its level.
                int[] places = tile.Voxels;
                // Else: the voxel of the first level that each voxel comes from, or -1 outside the tile.
                int[] roots = tile.Roots();
                merger?.Begin(tile.Voxels);
                SetInputs(first, parent, skip, tileCoords, tileIndex);
                Tensor[] outputs = null;
                try {
                    for (int l = first; ; l++) {
                        var next = await _levels[l].RunAndTakeAsync(sync);
                        _levels[l].DisposeOwned();
                        DisposeAll(outputs);
                        outputs = next;
                        if (l > first) {
                            // Each level keeps its buffers for the next tile, unless it gives them back. The GPU is done
                            // with the level before, because at most one part of a run is still waiting.
                            _levels[l - 1].ReleaseActivations();
                        }
                        if (l == last) {
                            float[] values = await DownloadAsync(outputs[0], sync);
                            if (guide == null) {
                                merger.AddFeatures(roots, values, Config.OutChannels);
                            } else {
                                Place(values, places, roots, output, Config.OutChannels);
                            }
                            break;
                        }
                        if (guide == null) {
                            (tileCoords, tileIndex) = Subdivide(tileCoords, await DownloadAsync(outputs[0], sync));
                        } else {
                            (tileCoords, tileIndex, places) = Follow(guide.Coords[l], guide.Index[l], children[l + 1], places);
                        }
                        // The margin shrinks with the levels that are left.
                        var near = tile.Near(tileCoords, l + 1 - first, VoxelTile.Margin(Config.Blocks, l + 1, levels));
                        tileCoords = Pick(tileCoords, near, 3);
                        tileIndex = Pick(tileIndex, near, 1);
                        if (guide != null) {
                            places = Pick(places, near, 1);
                        }
                        roots = RootsOfChildren(roots, tileIndex);
                        merger?.AddLevel(roots, tileCoords, tileIndex);
                        if (l + 1 == levels || tileIndex.Length == 0) {
                            break;
                        }
                        SetInputs(l + 1, outputs[^2], outputs[^1], tileCoords, tileIndex);
                    }
                } finally {
                    DisposeAll(outputs);
                }
                // The last readback of the tile waited for the GPU.
                for (int l = first; l < levels; l++) {
                    _levels[l].ReleaseActivations();
                }
            }
            if (guide != null) {
                return (guide.Coords[last - 1], output);
            }
            merger.Merge(made.Coords, made.Index);
            return (made.Coords[last - 1], features ? merger.MergeFeatures(Config.OutChannels) : Array.Empty<float>());
        }

        private void SetInputs(int level, Tensor parent, Tensor skip, int[] coords, int[] index) {
            var l = _levels[level];
            // The level keeps the tensors it gets until its run: they are disposed after it.
            var indexTensor = new Tensor<int>(new TensorShape(index.Length), index);
            var coordsTensor = new Tensor<int>(new TensorShape(index.Length, 3), coords);
            l.SetInput("parent", parent);
            l.SetInput("skip", skip);
            l.SetInput("index", indexTensor);
            l.SetInput("coords", coordsTensor);
            l.Owned.Add(indexTensor);
            l.Owned.Add(coordsTensor);
        }

        private static async Task<float[]> DownloadAsync(Tensor tensor, bool sync) {
            var values = tensor as Tensor<float>;
            using var readback = sync ? values.ReadbackAndClone() : await values.ReadbackAndCloneAsync();
            return readback.DownloadToArray();
        }

        /// <summary>The rows <paramref name="rows"/> of <paramref name="values"/>, with <paramref name="channels"/>
        /// values each.</summary>
        private static int[] Pick(int[] values, int[] rows, int channels) {
            var picked = new int[rows.Length * channels];
            for (int n = 0; n < rows.Length; n++) {
                for (int c = 0; c < channels; c++) {
                    picked[n * channels + c] = values[rows[n] * channels + c];
                }
            }
            return picked;
        }

        private static void Place(float[] values, int[] places, int[] roots, float[] output, int channels) {
            for (int n = 0; n < places.Length; n++) {
                if (roots[n] >= 0) {
                    Array.Copy(values, n * channels, output, (long)places[n] * channels, channels);
                }
            }
        }

        private static int[] RootsOfChildren(int[] roots, int[] index) {
            var children = new int[index.Length];
            for (int n = 0; n < index.Length; n++) {
                children[n] = roots[index[n] >> 3];
            }
            return children;
        }

        /// <summary>For each voxel, the place of its first child, and the number of children at the end: the children of a
        /// voxel follow each other.</summary>
        private static int[] FirstChildren(int[] index, int parents) {
            var first = new int[parents + 1];
            foreach (int i in index) {
                first[(i >> 3) + 1]++;
            }
            for (int n = 0; n < parents; n++) {
                first[n + 1] += first[n];
            }
            return first;
        }

        /// <summary>The children, among the voxels <paramref name="coords"/> and <paramref name="index"/> of a level, of
        /// the voxels of a tile at <paramref name="parents"/>, and their places in the level.</summary>
        private static (int[] coords, int[] index, int[] places) Follow(int[] coords, int[] index, int[] firstChildren, int[] parents) {
            int count = 0;
            foreach (int p in parents) {
                count += firstChildren[p + 1] - firstChildren[p];
            }
            var places = new int[count];
            var tileIndex = new int[count];
            int m = 0;
            for (int n = 0; n < parents.Length; n++) {
                for (int c = firstChildren[parents[n]]; c < firstChildren[parents[n] + 1]; c++) {
                    places[m] = c;
                    tileIndex[m++] = n * 8 + (index[c] & 7);
                }
            }
            return (Pick(coords, places, 3), tileIndex, places);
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
