using System;
using Doji.AI.Transformers;
using Doji.Gguf;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// TRELLIS's <c>SparseStructureDecoder</c> in a GGUF file (<c>ss_dec_conv3d_16l8_fp16</c> of TRELLIS-image-large,
    /// converted by tools/convert_ss_decoder.py), with the tensor names of the checkpoint. BLIP-3D uses it to turn the
    /// sparse structure latent into an occupancy grid.
    /// </summary>
    /// <remarks>
    /// The structure comes from the tensor names: the input layer, the ResBlocks of the middle block, then
    /// <c>blocks.i</c>, each a ResBlock (<c>conv1</c>, <c>conv2</c>) or an upsample (<c>conv</c>, a 3D pixel shuffle of 2),
    /// then the output layer. The float16 convolutions stay float16 on the GPU and are cast where a layer reads them; all
    /// arithmetic is float32.
    /// </remarks>
    internal static class DecoderGguf {

        public const string SparseStructureArchitecture = "trellis_ss_dec";

        /// <summary>The epsilon of <c>ChannelLayerNorm32</c>, torch's <c>nn.LayerNorm</c> default.</summary>
        private const float NormEps = 1e-5f;

        /// <summary>
        /// The decoder for a latent of <paramref name="resolution"/>³ cells.
        /// </summary>
        /// <remarks>
        /// Input <c>latent</c> (1, latent channels, r, r, r). Outputs <c>logits</c> (1, out channels, 4r, 4r, 4r), the
        /// occupancy logits, and <c>pooled</c> (1, out channels, 2r, 2r, 2r), their max pool of 2. A cell of the pooled
        /// grid is occupied where its logit is above 0, as blip3d's <c>occ_to_coords</c> takes it (any occupied cell
        /// of the 2 x 2 x 2 below it).
        /// </remarks>
        public static ModelFile BuildSparseStructureDecoder(GgufFile file, int resolution) {
            if (file.Architecture != SparseStructureArchitecture) {
                throw new ArgumentException($"{file.Path} holds no TRELLIS sparse structure decoder (general.architecture is {file.Architecture ?? "missing"}).");
            }
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            int latentChannels = w.Shape("input_layer.weight")[1];
            var latent = graph.AddInput<float>(new DynamicTensorShape(1, latentChannels, resolution, resolution, resolution), "latent");

            var h = Conv(w, latent, "input_layer");
            for (int i = 0; w.Has($"middle_block.{i}.conv1.weight"); i++) {
                h = ResBlock(w, h, $"middle_block.{i}.");
            }
            int r = resolution;
            for (int i = 0; ; i++) {
                string p = $"blocks.{i}.";
                if (w.Has(p + "conv1.weight")) {
                    h = ResBlock(w, h, p);
                } else if (w.Has(p + "conv.weight")) {
                    h = PixelShuffle3D(Conv(w, h, p + "conv"), r);
                    r *= 2;
                } else {
                    break;
                }
            }
            h = Conv(w, F.Swish(ChannelNorm(w, h, "out_layer.0")), "out_layer.2");
            graph.AddOutput(h, "logits");
            graph.AddOutput(F.MaxPool3D(h, 2), "pooled");
            return w.Compile();
        }

        /// <summary>A 3D convolution with stride 1 and "same" padding.</summary>
        private static FunctionalTensor Conv(GgufWeights w, FunctionalTensor x, string name) {
            int kernel = w.Shape(name + ".weight")[2];
            return F.Conv3D(x, w.Weight(name + ".weight"), w.Weight(name + ".bias"), padding: kernel / 2);
        }

        /// <summary>
        /// <c>ChannelLayerNorm32</c>: a LayerNorm over the channels of each cell, with weight and bias.
        /// </summary>
        /// <remarks>
        /// Upstream permutes to channels last and runs <c>nn.LayerNorm</c>. Inference Engine's LayerNormalization skips
        /// its dispatch above 65535 rows on the GPU (64³ cells are 262144), so this reduces over the channel axis
        /// instead, with the same two passes (the mean, then the mean of the squared differences).
        /// </remarks>
        private static FunctionalTensor ChannelNorm(GgufWeights w, FunctionalTensor x, string name) {
            int channels = w.Shape(name + ".weight")[0];
            var centered = x - F.ReduceMean(x, 1, keepdim: true);
            var variance = F.ReduceMean(centered * centered, 1, keepdim: true);
            return centered * F.RSqrt(variance + NormEps) * w.Weight(name + ".weight", channels, 1, 1, 1)
                 + w.Weight(name + ".bias", channels, 1, 1, 1);
        }

        /// <summary>
        /// <c>ResBlock3d</c>: norm, SiLU, conv, norm, SiLU, conv, plus the input (through a 1 x 1 x 1 conv where the
        /// channels change).
        /// </summary>
        private static FunctionalTensor ResBlock(GgufWeights w, FunctionalTensor x, string p) {
            var h = Conv(w, F.Swish(ChannelNorm(w, x, p + "norm1")), p + "conv1");
            h = Conv(w, F.Swish(ChannelNorm(w, h, p + "norm2")), p + "conv2");
            var skip = w.Has(p + "skip_connection.weight") ? Conv(w, x, p + "skip_connection") : x;
            return h + skip;
        }

        /// <summary>
        /// TRELLIS's <c>pixel_shuffle_3d</c> with a factor of 2: (1, 8C, r, r, r) to (1, C, 2r, 2r, 2r), channel
        /// c * 8 + a * 4 + b * 2 + d going to offset (a, b, d) of the 2 x 2 x 2 cell.
        /// </summary>
        private static FunctionalTensor PixelShuffle3D(FunctionalTensor x, int r) {
            var split = x.Reshape(new[] { 1, -1, 2, 2, 2, r, r, r });
            return split.Permute(new[] { 0, 1, 5, 2, 6, 3, 7, 4 }).Reshape(new[] { 1, -1, 2 * r, 2 * r, 2 * r });
        }
    }
}
