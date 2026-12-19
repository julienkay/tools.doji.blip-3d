using System;
using System.Collections.Generic;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// A box of the voxels of one level of a <see cref="SparseDecoder"/>, with the voxels around it that the convolutions
    /// of this level and the next ones reach. The boxes of all tiles hold each voxel once.
    /// </summary>
    internal sealed class VoxelTile {

        /// <summary>The voxels of the box and its margin, in ascending order.</summary>
        public int[] Voxels { get; }

        /// <summary>Whether each of <see cref="Voxels"/> is in the box.</summary>
        public bool[] Inside { get; }

        private readonly int[] _min, _max;

        private VoxelTile(int[] voxels, bool[] inside, int[] min, int[] max) {
            Voxels = voxels;
            Inside = inside;
            _min = min;
            _max = max;
        }

        /// <summary>
        /// The places in <paramref name="coords"/> of the voxels in the box of the tile and <paramref name="margin"/> voxels
        /// around it, in ascending order. <paramref name="coords"/> are voxels <paramref name="level"/> levels after that of
        /// the tile.
        /// </summary>
        public int[] Near(int[] coords, int level, int margin) {
            var near = new List<int>(coords.Length / 3);
            for (int n = 0; n < coords.Length / 3; n++) {
                bool inside = true;
                for (int a = 0; a < 3 && inside; a++) {
                    int c = coords[3 * n + a];
                    inside = c >= (_min[a] << level) - margin && c < (_max[a] + 1 << level) + margin;
                }
                if (inside) {
                    near.Add(n);
                }
            }
            return near.ToArray();
        }

        /// <summary>Each of <see cref="Voxels"/>, or -1 for those in the margin.</summary>
        public int[] Roots() {
            var roots = new int[Voxels.Length];
            for (int n = 0; n < roots.Length; n++) {
                roots[n] = Inside[n] ? Voxels[n] : -1;
            }
            return roots;
        }

        /// <summary>
        /// How far, in voxels of level <paramref name="first"/>, the output of a voxel depends on others when the levels from
        /// there up to <paramref name="levels"/> run. Each convolution reaches one voxel further: one before the blocks of a
        /// level, one in each block, and one that splits the voxels for the next level.
        /// </summary>
        public static int Margin(int[] blocks, int first, int levels) {
            int reach = 0;
            for (int l = levels - 1; l >= first; l--) {
                // From the voxels of the next level to those they come from.
                reach = (reach + 1) / 2;
                reach += blocks[l] + (l < levels - 1 ? 2 : 1);
            }
            return reach;
        }

        /// <summary>Splits the voxels <paramref name="coords"/> into tiles of at most <paramref name="voxels"/> voxels without
        /// their margin.</summary>
        public static List<VoxelTile> Split(int[] coords, int voxels, int margin) {
            var tiles = new List<VoxelTile>();
            var all = new int[coords.Length / 3];
            for (int n = 0; n < all.Length; n++) {
                all[n] = n;
            }
            Split(coords, all, voxels, margin, tiles);
            return tiles;
        }

        /// <summary>Cuts the box of <paramref name="inside"/> across its longest side, until the parts are small enough.</summary>
        private static void Split(int[] coords, int[] inside, int voxels, int margin, List<VoxelTile> tiles) {
            var min = new[] { int.MaxValue, int.MaxValue, int.MaxValue };
            var max = new[] { int.MinValue, int.MinValue, int.MinValue };
            foreach (int n in inside) {
                for (int a = 0; a < 3; a++) {
                    min[a] = Math.Min(min[a], coords[3 * n + a]);
                    max[a] = Math.Max(max[a], coords[3 * n + a]);
                }
            }
            int axis = 0;
            for (int a = 1; a < 3; a++) {
                if (max[a] - min[a] > max[axis] - min[axis]) {
                    axis = a;
                }
            }
            int parts = (inside.Length + voxels - 1) / voxels;
            if (parts > 1 && max[axis] > min[axis]) {
                int cut = Cut(coords, inside, axis, min[axis], max[axis], (long)inside.Length * (parts / 2) / parts);
                Split(coords, Array.FindAll(inside, n => coords[3 * n + axis] < cut), voxels, margin, tiles);
                Split(coords, Array.FindAll(inside, n => coords[3 * n + axis] >= cut), voxels, margin, tiles);
                return;
            }
            var members = new List<int>(inside.Length * 3 / 2);
            var flags = new List<bool>(inside.Length * 3 / 2);
            int next = 0;
            for (int n = 0; n < coords.Length / 3; n++) {
                bool near = true;
                for (int a = 0; a < 3 && near; a++) {
                    near = coords[3 * n + a] >= min[a] - margin && coords[3 * n + a] <= max[a] + margin;
                }
                if (near) {
                    bool member = next < inside.Length && inside[next] == n;
                    members.Add(n);
                    flags.Add(member);
                    next += member ? 1 : 0;
                }
            }
            tiles.Add(new VoxelTile(members.ToArray(), flags.ToArray(), min, max));
        }

        /// <summary>The coordinate on <paramref name="axis"/>, above <paramref name="min"/>, with about
        /// <paramref name="target"/> voxels below it.</summary>
        private static int Cut(int[] coords, int[] inside, int axis, int min, int max, long target) {
            var counts = new int[max - min + 1];
            foreach (int n in inside) {
                counts[coords[3 * n + axis] - min]++;
            }
            long below = counts[0];
            int cut = 1;
            while (cut < counts.Length - 1 && below + counts[cut] / 2 < target) {
                below += counts[cut++];
            }
            return min + cut;
        }
    }

    /// <summary>
    /// Puts the voxels that a <see cref="SparseDecoder"/> makes tile by tile in the order of a decoder that runs on all
    /// voxels at once: by parent voxel, then by child.
    /// </summary>
    /// <remarks>
    /// In that order the voxels that come from one voxel of the first tiled level, their root, follow each other at every
    /// level, and the roots are in their own order. Within a root a tile has the same order.
    /// </remarks>
    internal sealed class TileMerger {

        private sealed class Part {
            public int[] Roots, Coords, Index;
        }

        private readonly int _roots;
        private readonly List<int[]> _tiles = new List<int[]>();
        private readonly List<Part>[] _levels;
        private readonly List<float[]> _features = new List<float[]>();
        private int _level;
        private int[][] _places;

        /// <param name="coords">The voxels of the first tiled level.</param>
        /// <param name="levels">The number of levels after it.</param>
        public TileMerger(int[] coords, int levels) {
            _roots = coords.Length / 3;
            _levels = new List<Part>[levels];
            for (int l = 0; l < levels; l++) {
                _levels[l] = new List<Part>();
            }
        }

        /// <summary>Starts a tile with the voxels <paramref name="voxels"/> of the first level.</summary>
        public void Begin(int[] voxels) {
            // A tile that ended early has no voxels at the levels after that.
            FillLevels();
            _tiles.Add(voxels);
            _level = 0;
        }

        private void FillLevels() {
            while (_tiles.Count > 0 && _level < _levels.Length) {
                _levels[_level++].Add(new Part { Roots = Array.Empty<int>(), Coords = Array.Empty<int>(), Index = Array.Empty<int>() });
            }
            while (_features.Count < _tiles.Count) {
                _features.Add(Array.Empty<float>());
            }
        }

        /// <summary>Adds the voxels of the next level of the tile.</summary>
        /// <param name="roots">The root of each voxel, or -1 for one from the margin, which another tile makes.</param>
        public void AddLevel(int[] roots, int[] coords, int[] index) =>
            _levels[_level++].Add(new Part { Roots = roots, Coords = coords, Index = index });

        /// <summary>Adds the output of the last level of the tile.</summary>
        public void AddFeatures(int[] roots, float[] features, int channels) => _features.Add(features);

        /// <summary>Adds the voxels and indices of each level to <paramref name="coords"/> and
        /// <paramref name="index"/>.</summary>
        public void Merge(List<int[]> coords, List<int[]> index) {
            FillLevels();
            // The place among all voxels of the level of each voxel of each tile.
            _places = _tiles.ToArray();
            foreach (var parts in _levels) {
                var next = new int[_roots + 1];
                foreach (var part in parts) {
                    foreach (int root in part.Roots) {
                        if (root >= 0) {
                            next[root + 1]++;
                        }
                    }
                }
                for (int r = 0; r < _roots; r++) {
                    next[r + 1] += next[r];
                }
                int count = next[_roots];
                var allCoords = new int[3 * count];
                var allIndex = new int[count];
                var places = new int[parts.Count][];
                for (int t = 0; t < parts.Count; t++) {
                    var part = parts[t];
                    var parents = _places[t];
                    places[t] = new int[part.Roots.Length];
                    for (int n = 0; n < part.Roots.Length; n++) {
                        int root = part.Roots[n];
                        if (root < 0) {
                            places[t][n] = -1;
                            continue;
                        }
                        int place = next[root]++;
                        places[t][n] = place;
                        Array.Copy(part.Coords, 3 * n, allCoords, 3 * place, 3);
                        allIndex[place] = parents[part.Index[n] >> 3] * 8 + (part.Index[n] & 7);
                    }
                }
                parts.Clear();
                coords.Add(allCoords);
                index.Add(allIndex);
                _places = places;
            }
        }

        /// <summary>After <see cref="Merge"/>: the output of each voxel of the last level.</summary>
        public float[] MergeFeatures(int channels) {
            int count = 0;
            foreach (var places in _places) {
                foreach (int place in places) {
                    count = Math.Max(count, place + 1);
                }
            }
            var all = new float[(long)count * channels];
            for (int t = 0; t < _places.Length; t++) {
                for (int n = 0; n < _places[t].Length; n++) {
                    if (_places[t][n] >= 0) {
                        Array.Copy(_features[t], n * channels, all, (long)_places[t][n] * channels, channels);
                    }
                }
                _features[t] = null;
            }
            return all;
        }
    }
}
