using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;

namespace Doji.AI.Blip3D {

    internal enum ResizeFilter {
        /// <summary>The cubic with a = -0.5, with a support of 2 pixels.</summary>
        Bicubic,
        /// <summary>The windowed sinc with a support of 3 pixels.</summary>
        Lanczos,
    }

    /// <summary>
    /// Pillow's <c>Image.resize</c> for 8-bit channels, with its exact output: a pass along the rows, then one along the
    /// columns, each with fixed-point weights and rounded to bytes. When it shrinks an image, the filter widens to cover
    /// all source pixels.
    /// </summary>
    internal static class ImageResize {

        private const int PrecisionBits = 32 - 8 - 2;

        /// <param name="pixels">Interleaved channels, rows from the top.</param>
        public static byte[] Resize(byte[] pixels, int width, int height, int channels, int newWidth, int newHeight, ResizeFilter filter) {
            if (pixels.Length != width * height * channels) {
                throw new ArgumentException($"{width} x {height} pixels of {channels} channels need {width * height * channels} bytes, not {pixels.Length}.", nameof(pixels));
            }
            if (newWidth <= 0 || newHeight <= 0) {
                throw new ArgumentOutOfRangeException(nameof(newWidth), $"The new size {newWidth} x {newHeight} has no pixels.");
            }
            var current = new NativeArray<byte>(pixels, Allocator.TempJob);
            try {
                if (newWidth != width) {
                    using var weights = new Weights(width, newWidth, filter);
                    var output = new NativeArray<byte>(newWidth * height * channels, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
                    new RowsJob {
                        Input = current, Output = output, Starts = weights.Starts, Values = weights.Values, Taps = weights.Taps,
                        Width = width, NewWidth = newWidth, Channels = channels,
                    }.ScheduleParallel(height, 8, default).Complete();
                    current.Dispose();
                    current = output;
                }
                if (newHeight != height) {
                    using var weights = new Weights(height, newHeight, filter);
                    int stride = newWidth * channels;
                    var output = new NativeArray<byte>(stride * newHeight, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
                    new ColumnsJob {
                        Input = current, Output = output, Starts = weights.Starts, Values = weights.Values, Taps = weights.Taps,
                        Stride = stride,
                    }.ScheduleParallel(newHeight, 8, default).Complete();
                    current.Dispose();
                    current = output;
                }
                return current.ToArray();
            } finally {
                current.Dispose();
            }
        }

        /// <summary>
        /// The weights of the source pixels of each output pixel along one axis: Pillow's <c>precompute_coeffs</c> and
        /// <c>normalize_coeffs_8bpc</c>.
        /// </summary>
        private readonly struct Weights : IDisposable {

            /// <summary>The first source pixel of each output pixel.</summary>
            public readonly NativeArray<int> Starts;
            /// <summary><see cref="Taps"/> weights for each output pixel, 0 after its last source pixel.</summary>
            public readonly NativeArray<int> Values;
            public readonly int Taps;

            public Weights(int size, int newSize, ResizeFilter filter) {
                double scale = (double)size / newSize;
                double filterScale = Math.Max(scale, 1.0);
                double support = (filter == ResizeFilter.Lanczos ? 3.0 : 2.0) * filterScale;
                // No output pixel reads more source pixels than there are.
                Taps = Math.Min((int)Math.Ceiling(support) * 2 + 1, size);
                var starts = new int[newSize];
                var values = new int[newSize * Taps];
                var k = new double[Taps];
                for (int x = 0; x < newSize; x++) {
                    double center = (x + 0.5) * scale;
                    int begin = Math.Max((int)(center - support + 0.5), 0);
                    int count = Math.Min((int)(center + support + 0.5), size) - begin;
                    double sum = 0;
                    for (int i = 0; i < count; i++) {
                        double at = (i + begin - center + 0.5) * (1.0 / filterScale);
                        k[i] = filter == ResizeFilter.Lanczos ? Lanczos(at) : Bicubic(at);
                        sum += k[i];
                    }
                    starts[x] = begin;
                    for (int i = 0; i < count; i++) {
                        double v = (sum != 0 ? k[i] / sum : k[i]) * (1 << PrecisionBits);
                        values[x * Taps + i] = (int)(v < 0 ? v - 0.5 : v + 0.5);
                    }
                    // A run of Taps pixels from the start must stay inside the image.
                    int shift = begin + Taps - size;
                    if (shift > 0) {
                        Array.Copy(values, x * Taps, values, x * Taps + shift, Taps - shift);
                        Array.Clear(values, x * Taps, shift);
                        starts[x] -= shift;
                    }
                }
                Starts = new NativeArray<int>(starts, Allocator.TempJob);
                Values = new NativeArray<int>(values, Allocator.TempJob);
            }

            public void Dispose() {
                Starts.Dispose();
                Values.Dispose();
            }

            private static double Bicubic(double x) {
                const double a = -0.5;
                x = Math.Abs(x);
                return x < 1.0 ? ((a + 2.0) * x - (a + 3.0)) * x * x + 1
                    : x < 2.0 ? (((x - 5) * x + 8) * x - 4) * a
                    : 0.0;
            }

            private static double Lanczos(double x) => x >= -3.0 && x < 3.0 ? Sinc(x) * Sinc(x / 3) : 0.0;

            private static double Sinc(double x) {
                if (x == 0.0) {
                    return 1.0;
                }
                x *= Math.PI;
                return Math.Sin(x) / x;
            }
        }

        private static byte Clip(int sum) => (byte)Unity.Mathematics.math.clamp(sum >> PrecisionBits, 0, 255);

        [BurstCompile]
        private struct RowsJob : IJobFor {
            [ReadOnly] public NativeArray<byte> Input;
            [ReadOnly] public NativeArray<int> Starts, Values;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<byte> Output;
            public int Taps, Width, NewWidth, Channels;

            public void Execute(int y) {
                for (int x = 0; x < NewWidth; x++) {
                    int from = (y * Width + Starts[x]) * Channels;
                    for (int c = 0; c < Channels; c++) {
                        int sum = 1 << (PrecisionBits - 1);
                        for (int i = 0; i < Taps; i++) {
                            sum += Input[from + i * Channels + c] * Values[x * Taps + i];
                        }
                        Output[(y * NewWidth + x) * Channels + c] = Clip(sum);
                    }
                }
            }
        }

        [BurstCompile]
        private struct ColumnsJob : IJobFor {
            [ReadOnly] public NativeArray<byte> Input;
            [ReadOnly] public NativeArray<int> Starts, Values;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<byte> Output;
            public int Taps, Stride;

            public void Execute(int y) {
                var sums = new NativeArray<int>(Stride, Allocator.Temp);
                for (int x = 0; x < Stride; x++) {
                    sums[x] = 1 << (PrecisionBits - 1);
                }
                for (int i = 0; i < Taps; i++) {
                    int weight = Values[y * Taps + i];
                    int from = (Starts[y] + i) * Stride;
                    for (int x = 0; x < Stride; x++) {
                        sums[x] += Input[from + x] * weight;
                    }
                }
                for (int x = 0; x < Stride; x++) {
                    Output[y * Stride + x] = Clip(sums[x]);
                }
            }
        }
    }
}
