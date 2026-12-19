using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Fills the unknown pixels of an image from its known ones, as OpenCV's <c>inpaint</c> with <c>INPAINT_TELEA</c>
    /// on three 8-bit channels.
    /// </summary>
    /// <remarks>
    /// The fast marching method visits the unknown pixels in the order of their distance to the known ones. Each takes
    /// a weighted mean of the pixels within <see cref="Radius"/>, plus a term for the direction in which the image
    /// changes.
    /// </remarks>
    [BurstCompile(DisableSafetyChecks = true, FloatMode = FloatMode.Strict)]
    internal struct TeleaInpaint : IJob {

        /// <summary>The image, changed in place. The alpha channel is not used.</summary>
        public NativeArray<Color32> Image;

        /// <summary>Whether each pixel is known.</summary>
        [ReadOnly] public NativeArray<bool> KnownPixels;
        public int Width;
        public int Radius;

        public void Execute() => new FastMarch(Image, KnownPixels, Width, Radius).Run();

        /// <summary>The work of one image.</summary>
        /// <remarks>The work arrays have a border of one pixel, so (row, column) of them is pixel (row - 1, column - 1)
        /// of the image.</remarks>
        private struct FastMarch {

            private const byte Known = 0, Band = 1, Inside = 2, Change = 3;

            private NativeArray<Color32> _image;
            private NativeArray<byte> _state;
            private NativeArray<float> _distance;
            private readonly int _rows, _columns, _width, _radius;

            public FastMarch(NativeArray<Color32> image, NativeArray<bool> known, int width, int radius) {
                _image = image;
                _width = width;
                _radius = radius;
                _columns = width + 2;
                _rows = image.Length / width + 2;
                int count = _rows * _columns;
                _state = new NativeArray<byte>(count, Allocator.Temp);
                _distance = new NativeArray<float>(count, Allocator.Temp, NativeArrayOptions.UninitializedMemory);
                for (int i = 0; i < count; i++) {
                    _distance[i] = 1e6f;
                }
                for (int y = 1; y < _rows - 1; y++) {
                    for (int x = 1; x < _columns - 1; x++) {
                        _state[y * _columns + x] = known[(y - 1) * _width + x - 1] ? Known : Inside;
                    }
                }
            }

            public void Run() {
                var band = new NativeList<int>(Allocator.Temp);
                for (int y = 1; y < _rows - 1; y++) {
                    for (int x = 1; x < _columns - 1; x++) {
                        int i = y * _columns + x;
                        if (_state[i] == Known && (_state[i - 1] == Inside || _state[i + 1] == Inside ||
                            _state[i - _columns] == Inside || _state[i + _columns] == Inside)) {
                            band.Add(i);
                            _distance[i] = 0f;
                        }
                    }
                }
                if (band.Length > 0) {
                    MeasureKnown(band);
                    Fill(band);
                }
            }

            /// <summary>Gives the known pixels around the unknown ones their negative distance.</summary>
            private void MeasureKnown(NativeList<int> band) {
                var mask = _state;
                _state = Surroundings(mask, band);
                var heap = new Heap(band);
                while (heap.TryPop(out int at)) {
                    _state[at] = Change;
                    for (int k = 0; k < 4; k++) {
                        int i = at + Neighbor(k);
                        if (_state[i] == Inside) {
                            _distance[i] = Arrive(i);
                            _state[i] = Band;
                            heap.Push(i, _distance[i]);
                        }
                    }
                }
                for (int i = 0; i < _state.Length; i++) {
                    if (_state[i] == Change) {
                        _distance[i] = -_distance[i];
                    }
                }
                _state = mask;
            }

            /// <summary>Marks the known pixels within the radius of an unknown one, without the band.</summary>
            private NativeArray<byte> Surroundings(NativeArray<byte> mask, NativeList<int> band) {
                // The square around a pixel is a row of columns: the first pass spreads along the rows, the second down.
                var spread = new NativeArray<byte>(mask.Length, Allocator.Temp);
                var result = new NativeArray<byte>(mask.Length, Allocator.Temp);
                for (int y = 0; y < _rows; y++) {
                    int last = -_radius - 1;
                    for (int x = 0; x < _columns + _radius; x++) {
                        if (x < _columns && mask[y * _columns + x] == Inside) {
                            last = x;
                        }
                        if (x >= _radius && last >= x - 2 * _radius) {
                            spread[y * _columns + x - _radius] = 1;
                        }
                    }
                }
                for (int x = 1; x < _columns - 1; x++) {
                    int last = -_radius - 1;
                    for (int y = 0; y < _rows + _radius; y++) {
                        if (y < _rows && spread[y * _columns + x] != 0) {
                            last = y;
                        }
                        int row = y - _radius;
                        if (row >= 1 && row < _rows - 1 && last >= y - 2 * _radius && mask[row * _columns + x] != Inside) {
                            result[row * _columns + x] = Inside;
                        }
                    }
                }
                foreach (int i in band) {
                    result[i] = Known;
                }
                return result;
            }

            private void Fill(NativeList<int> band) {
                var falloff = new NativeArray<float>((2 * _radius + 1) * (2 * _radius + 1), Allocator.Temp);
                for (int y = -_radius; y <= _radius; y++) {
                    for (int x = -_radius; x <= _radius; x++) {
                        int sq = x * x + y * y;
                        // Zero marks the pixels outside the circle. The center pixel is never known.
                        falloff[(y + _radius) * (2 * _radius + 1) + x + _radius] =
                            sq == 0 || sq > _radius * _radius ? 0f : (float)(1.0 / (sq * math.sqrt((double)sq)));
                    }
                }
                var heap = new Heap(band);
                while (heap.TryPop(out int at)) {
                    _state[at] = Known;
                    for (int k = 0; k < 4; k++) {
                        int i = at + Neighbor(k);
                        if (_state[i] == Inside) {
                            _distance[i] = Arrive(i);
                            FillPixel(i / _columns, i % _columns, falloff);
                            _state[i] = Band;
                            heap.Push(i, _distance[i]);
                        }
                    }
                }
            }

            private int Neighbor(int k) => k == 0 ? -_columns : k == 1 ? -1 : k == 2 ? _columns : 1;

            /// <summary>The distance of a pixel from those of its neighbors.</summary>
            private float Arrive(int i) {
                float above = Arrive(i - _columns, i - 1), below = Arrive(i + _columns, i - 1);
                return math.min(math.min(above, below), math.min(Arrive(i - _columns, i + 1), Arrive(i + _columns, i + 1)));
            }

            private float Arrive(int i, int j) {
                double a = _distance[i], b = _distance[j];
                if (_state[i] != Inside && _state[j] != Inside) {
                    double d = a - b;
                    return (float)(math.abs(d) >= 1.0 ? 1.0 + math.min(a, b) : (a + b + math.sqrt(2.0 - d * d)) * 0.5);
                }
                return (float)(1.0 + (_state[i] != Inside ? a : _state[j] != Inside ? b : math.min(a, b)));
            }

            /// <summary>The change of the distance between two opposite neighbors of a pixel, as far as they are known.</summary>
            private float Slope(int i, int step) {
                bool next = _state[i + step] != Inside, previous = _state[i - step] != Inside;
                return next
                    ? previous ? (_distance[i + step] - _distance[i - step]) * 0.5f : _distance[i + step] - _distance[i]
                    : previous ? _distance[i] - _distance[i - step] : 0f;
            }

            private void FillPixel(int row, int column, NativeArray<float> falloff) {
                int center = row * _columns + column;
                float distance = _distance[center];
                var slope = new float2(Slope(center, 1), Slope(center, _columns));
                float3 sum = 0f, jx = 0f, jy = 0f;
                float weights = 1e-20f;
                int endRow = math.min(row + _radius, _rows - 2), endColumn = math.min(column + _radius, _columns - 2);
                for (int k = math.max(row - _radius, 1); k <= endRow; k++) {
                    for (int l = math.max(column - _radius, 1); l <= endColumn; l++) {
                        int i = k * _columns + l;
                        float near = falloff[(k - row + _radius) * (2 * _radius + 1) + l - column + _radius];
                        if (near == 0f || _state[i] == Inside) {
                            continue;
                        }
                        var r = new float2(column - l, row - k);
                        float level = (float)(1.0 / (double)(1f + math.abs(_distance[i] - distance)));
                        float direction = r.x * slope.x + r.y * slope.y;
                        if (math.abs((double)direction) <= 0.01) {
                            direction = 0.000001f;
                        }
                        float weight = math.abs(near * level * direction);

                        // OpenCV moves the samples of the gradient at the image border by one pixel. It also scales a
                        // difference over two pixels by 2, not by 0.5.
                        int up = k - 1 + (k == 1 ? 1 : 0), down = k - 1 - (k == _rows - 2 ? 1 : 0);
                        int left = l - 1 + (l == 1 ? 1 : 0), right = l - 1 - (l == _columns - 2 ? 1 : 0);
                        float3 gx = Difference(_state[i + 1] != Inside, _state[i - 1] != Inside,
                            up * _width + right + 1, up * _width + left - 1, up * _width + left, up * _width + right);
                        float3 gy = Difference(_state[i + _columns] != Inside, _state[i - _columns] != Inside,
                            (down + 1) * _width + left, (up - 1) * _width + left, up * _width + left, down * _width + left);
                        sum += weight * Pixel((k - 1) * _width + l - 1);
                        jx -= weight * (gx * r.x);
                        jy -= weight * (gy * r.y);
                        weights += weight;
                    }
                }
                float3 value = sum / weights + (jx + jy) / (math.sqrt(jx * jx + jy * jy) + 1e-20f);
                // OpenCV adds 0.5 and then rounds to the nearest integer, halves to the even one.
                var rounded = (int3)math.clamp(math.round((double3)value + 0.5), 0.0, 255.0);
                _image[(row - 1) * _width + column - 1] = new Color32((byte)rounded.x, (byte)rounded.y, (byte)rounded.z, 0);
            }

            /// <summary>The change of the image between two opposite neighbors, of which each may be unknown.</summary>
            private float3 Difference(bool hasNext, bool hasPrevious, int next, int previous, int afterPrevious, int beforeNext) {
                if (hasNext) {
                    return hasPrevious ? (Pixel(next) - Pixel(previous)) * 2f : Pixel(next) - Pixel(afterPrevious);
                }
                return hasPrevious ? Pixel(beforeNext) - Pixel(previous) : 0f;
            }

            private float3 Pixel(int i) {
                Color32 c = _image[i];
                return new float3(c.r, c.g, c.b);
            }

            /// <summary>A queue of pixels by distance. Pixels of the same distance leave in the order in which they came.</summary>
            private struct Heap {

                private struct Node {
                    public float Distance;
                    public int Order;
                    public int Pixel;

                    public bool Before(Node other) =>
                        Distance < other.Distance || (Distance == other.Distance && Order < other.Order);
                }

                private NativeList<Node> _nodes;
                private int _order;

                public Heap(NativeList<int> pixels) {
                    _nodes = new NativeList<Node>(2 * pixels.Length, Allocator.Temp);
                    _order = 0;
                    foreach (int pixel in pixels) {
                        Push(pixel, 0f);
                    }
                }

                public void Push(int pixel, float distance) {
                    var node = new Node { Distance = distance, Order = _order++, Pixel = pixel };
                    int at = _nodes.Length;
                    _nodes.Add(node);
                    while (at > 0) {
                        int parent = (at - 1) >> 2;
                        if (_nodes[parent].Before(node)) {
                            break;
                        }
                        _nodes[at] = _nodes[parent];
                        at = parent;
                    }
                    _nodes[at] = node;
                }

                public bool TryPop(out int pixel) {
                    if (_nodes.Length == 0) {
                        pixel = -1;
                        return false;
                    }
                    pixel = _nodes[0].Pixel;
                    int count = _nodes.Length - 1;
                    Node node = _nodes[count];
                    _nodes.Length = count;
                    if (count == 0) {
                        return true;
                    }
                    int at = 0;
                    while (true) {
                        int child = 4 * at + 1;
                        if (child >= count) {
                            break;
                        }
                        int best = child, end = math.min(child + 4, count);
                        for (int i = child + 1; i < end; i++) {
                            if (_nodes[i].Before(_nodes[best])) {
                                best = i;
                            }
                        }
                        if (node.Before(_nodes[best])) {
                            break;
                        }
                        _nodes[at] = _nodes[best];
                        at = best;
                    }
                    _nodes[at] = node;
                    return true;
                }
            }
        }
    }
}
