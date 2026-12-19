using System;
using System.Linq;
using System.Security.Cryptography;
using NUnit.Framework;
using UnityEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The framing and the resizing of input images against blip3d's <c>cond/prep.py</c> with Pillow: every byte must
    /// match. tools/tiny_pipelines/make_tiny_vision.py writes the reference.
    /// </summary>
    public class ConditionImageTest {

        /// <summary><c>test_image</c> of make_tiny_vision.py.</summary>
        internal static ConditionImage Pattern(int width, int height, bool alpha) {
            var rgba = new byte[4 * width * height];
            long r = 3L * width * width * height * height;
            for (int y = 0, i = 0; y < height; y++) {
                for (int x = 0; x < width; x++) {
                    long dx = 5 * x - 2 * width, dy = 5 * y - 3 * height;
                    long d = dx * dx * height * height + dy * dy * width * width;
                    rgba[i++] = (byte)(x * 7 + y * 3);
                    rgba[i++] = (byte)(x * y / 5);
                    rgba[i++] = (byte)(x * 255 / width + 40 * ((x / 9 + y / 7) % 2));
                    rgba[i++] = (byte)(!alpha || d < r ? 255 : d < 2 * r ? 120 : 0);
                }
            }
            return new ConditionImage(rgba, width, height, alpha);
        }

        [Test]
        public void Views_MatchPillow() {
            var lines = Resources.Load<TextAsset>("condition_images").text.Split('\n', StringSplitOptions.RemoveEmptyEntries);
            Assert.That(lines.Length, Is.EqualTo(15));
            foreach (string line in lines) {
                string[] c = line.Split(' ');
                var image = Pattern(int.Parse(c[0]), int.Parse(c[1]), c[2] == "1");
                int size = int.Parse(c[4]);
                var view = c[3] == "qwen" ? image.QwenView(32, 65536, size) : image.DinoView(size);
                using var sha = SHA256.Create();
                string hash = string.Concat(sha.ComputeHash(view.Pixels).Select(b => b.ToString("x2")));
                Assert.That($"{view.Width} {view.Height} {hash}", Is.EqualTo($"{c[5]} {c[6]} {c[7]}"), line);
            }
        }

        [TestCase(true)]
        [TestCase(false)]
        public void FromTexture_KeepsThePixels(bool readable) {
            var texture = new Texture2D(3, 2, TextureFormat.RGBA32, false);
            var pixels = Enumerable.Range(0, 6).Select(i => new Color32((byte)(40 * i), (byte)(255 - 30 * i), (byte)(7 * i), 255)).ToArray();
            texture.SetPixels32(pixels);
            texture.Apply(false, !readable);
            try {
                var image = ConditionImage.FromTexture(texture);
                Assert.That(image.HasAlpha);
                var view = image.QwenView(1, 1, 100);
                // Textures start at the bottom row, images at the top.
                var expected = new[] { 3, 4, 5, 0, 1, 2 }.SelectMany(i => new[] { pixels[i].r, pixels[i].g, pixels[i].b });
                Assert.That(view.Pixels, Is.EqualTo(expected));
            } finally {
                UnityEngine.Object.DestroyImmediate(texture);
            }
        }

        [Test]
        public void FromTexture_WithoutAlphaChannel_HasNoAlpha() {
            var texture = new Texture2D(2, 2, TextureFormat.RGB24, false);
            try {
                Assert.That(ConditionImage.FromTexture(texture).HasAlpha, Is.False);
            } finally {
                UnityEngine.Object.DestroyImmediate(texture);
            }
        }
    }
}
