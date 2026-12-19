using System;
using Unity.Burst;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using UnityEngine.Experimental.Rendering;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// A picture of the object to generate. Cut out the object for the best result: both encoders see it on black, and
    /// DINOv3 sees the square around its opaque pixels. An image without an alpha channel is used as it is, with its
    /// background.
    /// </summary>
    /// <remarks>
    /// The two encoders get different framings, as blip3d's <c>cond/prep.py</c>: Qwen3-VL the full image, DINOv3 the
    /// object alone.
    /// </remarks>
    public sealed class ConditionImage {

        /// <summary>blip3d's <c>MIN_IMG_PX</c>: the smallest side of the DINO crop before its last resize.</summary>
        private const int MinCropSize = 64;

        /// <summary>blip3d's <c>DINO_CAP_PX</c>: the longest side of an image with alpha before the crop.</summary>
        private const int MaxSizeBeforeCrop = 1024;

        private readonly byte[] _rgba;

        public int Width { get; }
        public int Height { get; }

        /// <summary>Whether the alpha channel separates the object from its background.</summary>
        public bool HasAlpha { get; }

        /// <param name="rgba">sRGB values with straight alpha, 4 bytes per pixel, rows from the top.</param>
        /// <param name="hasAlpha">false to ignore the alpha values.</param>
        public ConditionImage(byte[] rgba, int width, int height, bool hasAlpha = true) {
            _rgba = rgba ?? throw new ArgumentNullException(nameof(rgba));
            if (width <= 0 || height <= 0 || rgba.Length != 4 * width * height) {
                throw new ArgumentException($"{width} x {height} pixels need {4 * width * height} bytes, not {rgba.Length}.", nameof(rgba));
            }
            Width = width;
            Height = height;
            HasAlpha = hasAlpha;
        }

        /// <summary>
        /// The pixels of <paramref name="texture"/>. Its format says whether the image has an alpha channel. A texture
        /// that is not readable goes through the GPU, and this waits for it.
        /// </summary>
        public static ConditionImage FromTexture(Texture2D texture) {
            if (texture == null) {
                throw new ArgumentNullException(nameof(texture));
            }
            int width = texture.width, height = texture.height;
            var pixels = texture.isReadable ? texture.GetPixels32() : ReadBack(texture);
            var rgba = new byte[4 * width * height];
            for (int y = 0; y < height; y++) {
                int from = (height - 1 - y) * width, to = 4 * y * width;
                for (int x = 0; x < width; x++) {
                    var p = pixels[from + x];
                    rgba[to++] = p.r;
                    rgba[to++] = p.g;
                    rgba[to++] = p.b;
                    rgba[to++] = p.a;
                }
            }
            return new ConditionImage(rgba, width, height, GraphicsFormatUtility.HasAlphaChannel(texture.graphicsFormat));
        }

        /// <summary>The pixels in the order of a texture, rows from the bottom.</summary>
        internal Color32[] ToPixels() {
            var pixels = new Color32[Width * Height];
            for (int y = 0; y < Height; y++) {
                int from = 4 * y * Width, to = (Height - 1 - y) * Width;
                for (int x = 0; x < Width; x++, from += 4) {
                    pixels[to + x] = new Color32(_rgba[from], _rgba[from + 1], _rgba[from + 2], _rgba[from + 3]);
                }
            }
            return pixels;
        }

        private static Color32[] ReadBack(Texture2D texture) {
            // An sRGB target for an sRGB texture: the values that the file holds, in either color space of the project.
            var target = RenderTexture.GetTemporary(texture.width, texture.height, 0, RenderTextureFormat.ARGB32,
                texture.isDataSRGB ? RenderTextureReadWrite.sRGB : RenderTextureReadWrite.Linear);
            var active = RenderTexture.active;
            var copy = new Texture2D(texture.width, texture.height, TextureFormat.RGBA32, false, !texture.isDataSRGB);
            try {
                Graphics.Blit(texture, target);
                RenderTexture.active = target;
                copy.ReadPixels(new Rect(0, 0, texture.width, texture.height), 0, 0, false);
                return copy.GetPixels32();
            } finally {
                RenderTexture.active = active;
                RenderTexture.ReleaseTemporary(target);
                if (Application.isPlaying) {
                    UnityEngine.Object.Destroy(copy);
                } else {
                    UnityEngine.Object.DestroyImmediate(copy);
                }
            }
        }

        /// <summary>
        /// The full image on black for Qwen3-VL, at the size its processor gives it. First, an image of more than
        /// <paramref name="maxPixels"/> pixels shrinks to that (blip3d's <c>cap_image</c>). Then both sides become
        /// multiples of <paramref name="factor"/> (transformers' <c>smart_resize</c>).
        /// </summary>
        internal RgbImage QwenView(int factor, int minPixels, int maxPixels) {
            var view = OnBlack(_rgba, Width, Height, HasAlpha);
            if ((long)view.Width * view.Height > maxPixels) {
                double s = Math.Sqrt(maxPixels / ((double)view.Width * view.Height));
                view = view.Resize(Math.Max(32, Round(view.Width * s)), Math.Max(32, Round(view.Height * s)), ResizeFilter.Lanczos);
            }
            var (height, width) = SmartResize(view.Height, view.Width, factor, minPixels, 16777216);
            return view.Resize(width, height, ResizeFilter.Bicubic);
        }

        /// <summary>The object on black for DINOv3, <paramref name="size"/> pixels square (blip3d's <c>dino_view</c> and
        /// <c>dino_pixels</c>).</summary>
        internal RgbImage DinoView(int size) {
            byte[] rgba = _rgba;
            int width = Width, height = Height;
            if (HasAlpha) {
                int longest = Math.Max(width, height);
                if (longest > MaxSizeBeforeCrop) {
                    double s = (double)MaxSizeBeforeCrop / longest;
                    int w = Math.Max(1, (int)(width * s)), h = Math.Max(1, (int)(height * s));
                    rgba = ResizeWithAlpha(rgba, width, height, w, h);
                    (width, height) = (w, h);
                }
                (rgba, width, height) = CropToObject(rgba, width, height);
            }
            var view = OnBlack(rgba, width, height, HasAlpha);
            if (view.Width < MinCropSize || view.Height < MinCropSize) {
                double s = (double)MinCropSize / Math.Min(view.Width, view.Height);
                view = view.Resize(Math.Max(MinCropSize, Round(view.Width * s)), Math.Max(MinCropSize, Round(view.Height * s)), ResizeFilter.Lanczos);
            }
            return view.Resize(size, size, ResizeFilter.Lanczos);
        }

        /// <summary>Rounds halves to even, as Python does.</summary>
        private static int Round(double v) => (int)Math.Round(v, MidpointRounding.ToEven);

        /// <summary>transformers' <c>smart_resize</c> of the Qwen image processors.</summary>
        internal static (int height, int width) SmartResize(int height, int width, int factor, int minPixels, int maxPixels) {
            if (Math.Max(height, width) > 200L * Math.Min(height, width)) {
                throw new ArgumentException($"An image of {width} x {height} pixels is too narrow. The longer side can be at most 200 times the shorter one.");
            }
            long h = (long)Round((double)height / factor) * factor, w = (long)Round((double)width / factor) * factor;
            if (h * w > maxPixels) {
                double beta = Math.Sqrt((double)height * width / maxPixels);
                h = Math.Max(factor, (long)Math.Floor(height / beta / factor) * factor);
                w = Math.Max(factor, (long)Math.Floor(width / beta / factor) * factor);
            } else if (h * w < minPixels) {
                double beta = Math.Sqrt(minPixels / ((double)height * width));
                h = (long)Math.Ceiling(height * beta / factor) * factor;
                w = (long)Math.Ceiling(width * beta / factor) * factor;
            }
            return ((int)h, (int)w);
        }

        /// <summary>
        /// The square around the pixels with an alpha above 80 %, or above 0 if there are none (blip3d's
        /// <c>alpha_crop</c>). The part of the square outside the image is transparent.
        /// </summary>
        private static (byte[] rgba, int width, int height) CropToObject(byte[] rgba, int width, int height) {
            if (!TryBounds(rgba, width, height, 204, out int x0, out int y0, out int x1, out int y1) &&
                !TryBounds(rgba, width, height, 0, out x0, out y0, out x1, out y1)) {
                return (rgba, width, height);
            }
            double cx = (x0 + x1) / 2.0, cy = (y0 + y1) / 2.0;
            int half = Math.Max(Math.Max(x1 - x0, y1 - y0), 2) / 2;
            int left = Round(cx - half), top = Round(cy - half);
            int w = Round(cx + half) - left, h = Round(cy + half) - top;
            var crop = new byte[4 * w * h];
            int from = Math.Max(left, 0), to = Math.Min(left + w, width);
            for (int y = Math.Max(top, 0); y < Math.Min(top + h, height); y++) {
                Buffer.BlockCopy(rgba, 4 * (y * width + from), crop, 4 * ((y - top) * w + from - left), 4 * (to - from));
            }
            return (crop, w, h);
        }

        private static bool TryBounds(byte[] rgba, int width, int height, int threshold, out int x0, out int y0, out int x1, out int y1) {
            (x0, y0, x1, y1) = (width, height, -1, -1);
            for (int y = 0, i = 3; y < height; y++) {
                for (int x = 0; x < width; x++, i += 4) {
                    if (rgba[i] > threshold) {
                        x0 = Math.Min(x0, x);
                        x1 = Math.Max(x1, x);
                        y0 = Math.Min(y0, y);
                        y1 = y;
                    }
                }
            }
            return x1 >= 0;
        }

        /// <summary>Pillow's resize of an RGBA image: the colors are multiplied by alpha during the resize.</summary>
        private static byte[] ResizeWithAlpha(byte[] rgba, int width, int height, int newWidth, int newHeight) {
            var pixels = (byte[])rgba.Clone();
            for (int i = 0; i < pixels.Length; i += 4) {
                int a = pixels[i + 3];
                for (int c = 0; c < 3; c++) {
                    int v = pixels[i + c] * a + 128;
                    pixels[i + c] = (byte)(((v >> 8) + v) >> 8);
                }
            }
            pixels = ImageResize.Resize(pixels, width, height, 4, newWidth, newHeight, ResizeFilter.Lanczos);
            for (int i = 0; i < pixels.Length; i += 4) {
                int a = pixels[i + 3];
                if (a != 0 && a != 255) {
                    for (int c = 0; c < 3; c++) {
                        pixels[i + c] = (byte)Math.Min(255 * pixels[i + c] / a, 255);
                    }
                }
            }
            return pixels;
        }

        /// <summary>The colors times alpha, rounded down (blip3d's <c>composite_black</c>), or without
        /// <paramref name="alpha"/> the colors alone.</summary>
        private static RgbImage OnBlack(byte[] rgba, int width, int height, bool alpha) {
            using var input = new NativeArray<byte>(rgba, Allocator.TempJob);
            using var output = new NativeArray<byte>(3 * width * height, Allocator.TempJob, NativeArrayOptions.UninitializedMemory);
            new OnBlackJob { Input = input, Output = output, Alpha = alpha }.ScheduleParallel(width * height, 4096, default).Complete();
            return new RgbImage(output.ToArray(), width, height);
        }

        [BurstCompile]
        private struct OnBlackJob : IJobFor {
            [ReadOnly] public NativeArray<byte> Input;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeArray<byte> Output;
            public bool Alpha;

            public void Execute(int i) {
                var color = new float3(Input[4 * i], Input[4 * i + 1], Input[4 * i + 2]);
                if (Alpha) {
                    color = color / 255f * (Input[4 * i + 3] / 255f) * 255f;
                }
                for (int c = 0; c < 3; c++) {
                    Output[3 * i + c] = (byte)color[c];
                }
            }
        }
    }

    /// <summary>An image of 3 bytes per pixel, rows from the top.</summary>
    internal sealed class RgbImage {

        public readonly byte[] Pixels;
        public readonly int Width, Height;

        public RgbImage(byte[] pixels, int width, int height) {
            (Pixels, Width, Height) = (pixels, width, height);
        }

        public RgbImage Resize(int width, int height, ResizeFilter filter) => width == Width && height == Height
            ? this
            : new RgbImage(ImageResize.Resize(Pixels, Width, Height, 3, width, height, filter), width, height);

        /// <summary>
        /// The normalized pixels <c>(value / 255 - mean) / std</c> of each square patch, all of one channel after the
        /// other, as the weight of a patch embedding has them. The patches go row by row; with a
        /// <paramref name="merge"/> above 1, block by block of merge x merge patches, as Qwen's processor orders them.
        /// </summary>
        public void Patches(int patch, int merge, float3 mean, float3 std, NativeSlice<float> output) {
            using var input = new NativeArray<byte>(Pixels, Allocator.TempJob);
            int columns = Width / patch, rows = Height / patch;
            new PatchesJob {
                Input = input, Output = output, Width = Width, Patch = patch, Merge = merge, Columns = columns, Mean = mean, Std = std,
            }.ScheduleParallel(rows * columns, 16, default).Complete();
        }

        /// <summary>The (row, column) of patch <paramref name="n"/> in the order of <see cref="Patches"/>.</summary>
        public static int2 PatchAt(int n, int columns, int merge) {
            int block = n / (merge * merge), inside = n % (merge * merge), blocks = columns / merge;
            return new int2(block / blocks * merge + inside / merge, block % blocks * merge + inside % merge);
        }

        [BurstCompile]
        private struct PatchesJob : IJobFor {
            [ReadOnly] public NativeArray<byte> Input;
            [NativeDisableParallelForRestriction, WriteOnly] public NativeSlice<float> Output;
            public int Width, Patch, Merge, Columns;
            public float3 Mean, Std;

            public void Execute(int n) {
                int2 at = PatchAt(n, Columns, Merge) * Patch;
                int to = n * 3 * Patch * Patch;
                for (int c = 0; c < 3; c++) {
                    for (int y = 0; y < Patch; y++) {
                        int from = 3 * ((at.x + y) * Width + at.y) + c;
                        for (int x = 0; x < Patch; x++) {
                            Output[to++] = (Input[from + 3 * x] / 255f - Mean[c]) / Std[c];
                        }
                    }
                }
            }
        }
    }
}
