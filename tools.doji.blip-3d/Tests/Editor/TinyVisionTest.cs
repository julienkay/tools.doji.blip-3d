using System;
using System.Linq;
using Doji.AI.ModelHub;
using NUnit.Framework;
using Unity.InferenceEngine;
using Unity.Mathematics;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>
    /// The encoders of the image conditioning on tiny random models against transformers and blip3d.
    /// tools/tiny_pipelines/make_tiny_vision.py makes the models and the reference data.
    /// </summary>
    public class TinyVisionTest {

        private const int ImageToken = 5, Channels = 64, DeepStackLayers = 2;

        private static string Tiny(string file) => Hub.GetFilePath(TinyModels.SparseStructure, file);

        [TestCase(BackendType.GPUCompute)]
        [TestCase(BackendType.CPU)]
        public void Dino_MatchesUpstream(BackendType backend) {
            using var encoder = DinoEncoder.FromGguf(Tiny("tiny_dinov3.gguf"), backend);
            var images = new[] { ConditionImageTest.Pattern(90, 70, true), ConditionImageTest.Pattern(37, 50, true) };
            var (tokens, views) = SyncTask.Run(encoder.EncodeAsync(images, size: 16, sync: true));
            using (tokens) {
                Assert.That(tokens.shape, Is.EqualTo(new TensorShape(1, 2 * (5 + 16), 128)));
                Assert.That(views, Is.EqualTo(Enumerable.Range(0, 42).Select(i => i / 21)));
                TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_dino_tokens"), tokens.DownloadToArray(), 1e-5f, "DINO tokens");
            }
        }

        /// <summary>The two images of the reference, 24 x 16 and 16 x 32 pixels, as the processor gives them.</summary>
        private static RgbImage[] Views() => new[] { (24, 16), (16, 32) }.Select(s => Rgb(s.Item1, s.Item2)).ToArray();

        // Sides that are multiples of the factor, and at least the smallest size: the view is the image itself.
        private static RgbImage Rgb(int width, int height) => ConditionImageTest.Pattern(width, height, false).QwenView(8, 1, int.MaxValue);

        [TestCase(BackendType.GPUCompute)]
        [TestCase(BackendType.CPU)]
        public void Qwen_MatchesTransformers(BackendType backend) {
            using var vision = QwenVisionEncoder.FromGguf(Tiny("tiny_mmproj_qwen3vl.gguf"), backend);
            using var features = SyncTask.Run(vision.EncodeAsync(Views(), sync: true));
            Assert.That(features.Grids, Is.EqualTo(new[] { new int2(2, 3), new int2(4, 2) }));
            const int tokens = 6 + 8;
            Assert.That(features.Features.shape, Is.EqualTo(new TensorShape(1 + DeepStackLayers, 1 + tokens, Channels)));
            float[] actual = features.Features.DownloadToArray();
            for (int i = 0; i <= DeepStackLayers; i++) {
                Assert.That(actual.Skip(i * (1 + tokens) * Channels).Take(Channels), Is.All.Zero, "row of the text tokens");
            }
            float[] images = Enumerable.Range(0, 1 + DeepStackLayers)
                .SelectMany(i => actual.Skip((i * (1 + tokens) + 1) * Channels).Take(tokens * Channels)).ToArray();
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_qwen_image_features"), images, 1e-5f, "vision features");

            int[] ids = TestUtils.LoadInts("tiny_qwen_image_ids");
            var prompt = new QwenEncoder.Prompt(ids, ImageToken, features.Grids);
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_qwen_image_rc"), prompt.Cells, 1e-6f, "cells");
            Assert.That(prompt.Views, Is.EqualTo(TestUtils.LoadInts("tiny_qwen_image_views")));
            using var language = QwenEncoder.FromGguf(Tiny("tiny_qwen3vl.gguf"), backend);
            using var hidden = SyncTask.Run(language.RunAsync(prompt, features.Features, Enumerable.Range(0, ids.Length).ToArray(), sync: true));
            TestUtils.AssertClose(TestUtils.LoadFromFile("tiny_qwen_image_hidden"), hidden.DownloadToArray(), 2e-5f, "hidden states");
        }

        [Test]
        public void DinoFile_IsNoVisionTower() {
            Assert.Throws<NotSupportedException>(() => QwenVisionEncoder.FromGguf(Tiny("tiny_dinov3.gguf")));
            Assert.Throws<NotSupportedException>(() => DinoEncoder.FromGguf(Tiny("tiny_mmproj_qwen3vl.gguf")));
        }
    }
}
