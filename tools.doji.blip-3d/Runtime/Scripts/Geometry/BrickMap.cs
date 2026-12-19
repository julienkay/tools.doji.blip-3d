using System;
using Unity.Collections;
using Unity.Mathematics;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Finds the index stored for a cell of a sparse cubic grid, in place of the hash maps of CuMesh and flex_gemm.
    /// </summary>
    /// <remarks>
    /// The grid is split into bricks of 8³ cells. A table holds the start of each brick, and only bricks with a stored
    /// cell take memory. A lookup is two array reads.
    /// </remarks>
    internal struct BrickMap : IDisposable {

        private const int Cells = 512;

        private NativeArray<int> _bricks;
        private NativeList<int> _values;
        private readonly int _size;
        private readonly int _side;

        /// <param name="size">The number of cells along each axis.</param>
        /// <param name="allocator">The allocator of the table and the bricks.</param>
        public BrickMap(int size, Allocator allocator) {
            _size = size;
            _side = (size + 7) >> 3;
            _bricks = new NativeArray<int>(_side * _side * _side, allocator);
            _values = new NativeList<int>(allocator);
        }

        /// <summary>The index stored for <paramref name="cell"/>, or -1 if it has none or lies outside the grid.</summary>
        public int Find(int3 cell) {
            if (math.any(cell < 0 | cell >= _size)) {
                return -1;
            }
            int brick = _bricks[Brick(cell)];
            return brick == 0 ? -1 : _values[(brick - 1) * Cells + Local(cell)];
        }

        /// <summary>Stores <paramref name="value"/> for <paramref name="cell"/> if the cell has no index yet.</summary>
        /// <returns>Whether the cell had no index.</returns>
        public bool TryAdd(int3 cell, int value) {
            int b = Brick(cell);
            int brick = _bricks[b];
            if (brick == 0) {
                int start = _values.Length;
                _values.AddReplicate(-1, Cells);
                brick = start / Cells + 1;
                _bricks[b] = brick;
            }
            int slot = (brick - 1) * Cells + Local(cell);
            if (_values[slot] >= 0) {
                return false;
            }
            _values[slot] = value;
            return true;
        }

        private int Brick(int3 cell) => ((cell.x >> 3) * _side + (cell.y >> 3)) * _side + (cell.z >> 3);

        private static int Local(int3 cell) => (cell.x & 7) << 6 | (cell.y & 7) << 3 | (cell.z & 7);

        public void Dispose() {
            _bricks.Dispose();
            _values.Dispose();
        }
    }
}
