using System;
using Doji.AI.Transformers;
using Doji.Gguf;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// TRELLIS.2's sparse U-Net decoders (<c>SparseUnetVaeDecoder</c>) in a GGUF file, with the tensor names of the
    /// checkpoint, as one graph per resolution level: the shape decoder (<c>FlexiDualGridVaeDecoder</c>,
    /// <c>shape_dec_next_dc_f16c32_fp16</c> of TRELLIS.2-4B) and the texture decoder
    /// (<c>tex_dec_next_dc_f16c32_fp16</c>), converted by tools/convert_shape_decoder.py.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Level i runs <c>blocks.i.j</c> (ConvNeXt blocks: a submanifold 3 x 3 x 3 convolution, a LayerNorm and an MLP) on
    /// the voxels of a grid of R 2^i, then a <c>SparseResBlockC2S3d</c> splits each voxel into some children of its
    /// 2 x 2 x 2 cell. The shape decoder predicts which children exist (<c>to_subdiv</c>); the texture decoder takes the
    /// shape decoder's choice. Which children exist is known only after the level runs, so the split happens between
    /// the graphs: level i outputs the logits of the children (<c>subdiv</c>, shape decoder only), the first
    /// convolution of the split (<c>parent</c>, 8 C' channels per voxel) and its input (<c>skip</c>); the caller picks
    /// the children and level i + 1 gathers their channels.
    /// </para>
    /// <para>
    /// The file also holds <c>latent_mean</c> and <c>latent_std</c>, the normalization of the latent of the TRELLIS.2
    /// flow that the decoder decodes: level 0 takes the latent that the flow samples and de-normalizes it.
    /// </para>
    /// </remarks>
    internal static class SparseDecoderGguf {

        public const string ShapeArchitecture = "trellis2_shape_dec";
        public const string TextureArchitecture = "trellis2_tex_dec";

        /// <summary>The largest side of a grid whose neighbors <see cref="SparseConv"/> finds.</summary>
        public const int MaxResolution = 1024;

        /// <summary>The epsilon of the norms of the blocks (<c>LayerNorm32</c> with eps 1e-6).</summary>
        private const float BlockEps = 1e-6f;

        /// <summary>The epsilon of the norm before the output layer (<c>F.layer_norm</c>'s default).</summary>
        private const float OutputEps = 1e-5f;

        /// <summary>The structure of a decoder: the channels and blocks of each level.</summary>
        public sealed class Config {
            /// <summary>Whether the decoder predicts its subdivisions (the shape decoder) or takes them (the texture
            /// decoder).</summary>
            public bool PredictsSubdivision;
            /// <summary>The side of the grid of the output voxels.</summary>
            public int Resolution;
            /// <summary>The range of the dual vertices around their voxel, <c>voxel_margin</c>.</summary>
            public float VoxelMargin;
            public int LatentChannels;
            public int OutChannels;
            /// <summary>The channels of each level.</summary>
            public int[] Channels;
            /// <summary>The number of ConvNeXt blocks of each level.</summary>
            public int[] Blocks;

            public int Levels => Channels.Length;

            /// <summary>The side of the grid of level <paramref name="level"/>.</summary>
            public int LevelResolution(int level) => Resolution >> (Levels - 1 - level);
        }

        public static Config ReadConfig(GgufFile file) {
            string architecture = file.Architecture;
            if (architecture != ShapeArchitecture && architecture != TextureArchitecture) {
                throw new ArgumentException($"{file.Path} holds no TRELLIS.2 shape or texture decoder (general.architecture is {architecture ?? "missing"}).");
            }
            bool Has(string name) => file.ContainsTensor(name);
            int Rows(string name) => checked((int)file.GetTensor(name).Shape[0]);
            var channels = new System.Collections.Generic.List<int>();
            var blocks = new System.Collections.Generic.List<int>();
            int c = Rows("from_latent.weight");
            for (int i = 0; ; i++) {
                int j = 0;
                while (Has($"blocks.{i}.{j}.conv.weight")) {
                    j++;
                }
                channels.Add(c);
                blocks.Add(j);
                string up = $"blocks.{i}.{j}.";
                if (!Has(up + "conv1.weight")) {
                    break;
                }
                c = Rows(up + "conv2.weight");
            }
            bool predicts = Has($"blocks.0.{blocks[0]}.to_subdiv.weight");
            if (predicts != (architecture == ShapeArchitecture)) {
                throw new ArgumentException(predicts ? $"{file.Path}: a texture decoder that predicts its subdivisions."
                    : $"{file.Path}: a shape decoder that does not predict its subdivisions.");
            }
            return new Config {
                PredictsSubdivision = predicts,
                Resolution = file.GetValue<int>(architecture + ".resolution"),
                VoxelMargin = file.GetValue(architecture + ".voxel_margin", 0.5f),
                LatentChannels = checked((int)file.GetTensor("from_latent.weight").Shape[1]),
                OutChannels = Rows("output_layer.weight"),
                Channels = channels.ToArray(),
                Blocks = blocks.ToArray(),
            };
        }

        /// <summary>
        /// The graph of level <paramref name="level"/>.
        /// </summary>
        /// <remarks>
        /// Level 0 has the inputs <c>latent</c> (N, latent channels), the normalized latent, and <c>coords</c>
        /// (N, 3) int. A later level has the inputs <c>parent</c> and <c>skip</c> of the level before, <c>index</c> (M)
        /// int, the child of each new voxel (parent voxel * 8 + child, the child's offset in the cell being
        /// (child &amp; 1, child &gt;&gt; 1 &amp; 1, child &gt;&gt; 2 &amp; 1)), and <c>coords</c> (M, 3) int. The last level outputs
        /// <c>out</c> (M, out channels); the others <c>subdiv</c> (N, 8) if the decoder predicts its subdivisions,
        /// <c>parent</c> (N, 8 C') and <c>skip</c> (N, C). The texture decoder's <c>out</c> is the network's output
        /// times 0.5 plus 0.5, as blip3d's <c>decode</c> takes it.
        /// </remarks>
        public static ModelFile BuildLevel(GgufFile file, Config config, int level) {
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            int c = config.Channels[level];
            // The side of the grid only bounds the coordinates, so one graph serves every grid up to this one.
            const int resolution = MaxResolution;
            FunctionalTensor h, coords;
            if (level == 0) {
                var latent = graph.AddInput<float>(new DynamicTensorShape(-1, config.LatentChannels), "latent");
                coords = graph.AddInput<int>(new DynamicTensorShape(-1, 3), "coords");
                var raw = latent * w.Weight("latent_std") + w.Weight("latent_mean");
                h = Linear(w, raw, "from_latent");
            } else {
                int previous = config.Channels[level - 1];
                var parent = graph.AddInput<float>(new DynamicTensorShape(-1, 8 * c), "parent");
                var skip = graph.AddInput<float>(new DynamicTensorShape(-1, previous), "skip");
                var index = graph.AddInput<int>(new DynamicTensorShape(-1), "index");
                coords = graph.AddInput<int>(new DynamicTensorShape(-1, 3), "coords");
                var neighborsOfChildren = SparseConv.NeighborMap(coords, resolution);
                h = parent.Reshape(new[] { -1, c }).IndexSelect(0, index);
                // SparseResBlockC2S3d's skip: the input's channels split over the 8 children, each repeated.
                int share = previous / 8, repeat = c / share;
                var x = skip.Reshape(new[] { -1, share }).IndexSelect(0, index);
                if (repeat > 1) {
                    var ones = new float[repeat];
                    Array.Fill(ones, 1f);
                    x = (x.Unsqueeze(2) * F.Constant(new TensorShape(1, 1, repeat), ones)).Reshape(new[] { -1, c });
                }
                string up = $"blocks.{level - 1}.{config.Blocks[level - 1]}.";
                h = Conv(w, Norm(h, c, BlockEps, silu: true), neighborsOfChildren, up + "conv2") + x;
                return Finish(w, graph, config, level, h, neighborsOfChildren);
            }
            var neighbors = SparseConv.NeighborMap(coords, resolution);
            return Finish(w, graph, config, level, h, neighbors);
        }

        private static ModelFile Finish(GgufWeights w, FunctionalGraph graph, Config config, int level, FunctionalTensor h,
            FunctionalTensor neighbors) {
            for (int j = 0; j < config.Blocks[level]; j++) {
                h = ConvNeXt(w, h, neighbors, $"blocks.{level}.{j}.");
            }
            if (level == config.Levels - 1) {
                var output = Linear(w, Norm(h, config.Channels[level], OutputEps, silu: false), "output_layer");
                graph.AddOutput(config.PredictsSubdivision ? output : output * 0.5f + 0.5f, "out");
                return w.Compile();
            }
            string up = $"blocks.{level}.{config.Blocks[level]}.";
            if (config.PredictsSubdivision) {
                graph.AddOutput(Linear(w, h, up + "to_subdiv"), "subdiv");
            }
            graph.AddOutput(Conv(w, AffineNorm(w, h, up + "norm1", silu: true), neighbors, up + "conv1"), "parent");
            graph.AddOutput(h, "skip");
            return w.Compile();
        }

        /// <summary><c>SparseConvNeXtBlock3d</c>: conv, LayerNorm, Linear, SiLU, Linear, plus the input.</summary>
        private static FunctionalTensor ConvNeXt(GgufWeights w, FunctionalTensor x, FunctionalTensor neighbors, string p) {
            var h = AffineNorm(w, Conv(w, x, neighbors, p + "conv"), p + "norm", silu: false);
            h = Linear(w, h, p + "mlp.0");
            return Linear(w, h * F.Sigmoid(h), p + "mlp.2") + x;
        }

        /// <summary>
        /// A submanifold 3 x 3 x 3 convolution with the (Co, 3, 3, 3, Ci) weight of flex_gemm. A float16 or Q8_0 weight
        /// stays packed on the GPU and the convolution reads it as it is; other types load as float32.
        /// </summary>
        private static FunctionalTensor Conv(GgufWeights w, FunctionalTensor x, FunctionalTensor neighbors, string name) {
            var shape = w.Shape(name + ".weight");
            int co = shape[0], ci = shape[^1];
            var bias = w.Weight(name + ".bias");
            var packed = w.PackedWeight(name + ".weight", out var format, BlockQuantFormat.F16, BlockQuantFormat.Q8_0);
            if (packed != null && SparseConv.Supports(format, ci)) {
                return SparseConv.Submanifold3x3x3(x, neighbors, packed, format, co, bias);
            }
            return SparseConv.Submanifold3x3x3(x, neighbors, w.Weight(name + ".weight", co, 27 * ci), bias);
        }

        private static FunctionalTensor Linear(GgufWeights w, FunctionalTensor x, string name) =>
            w.MatMul(x, name + ".weight") + w.Weight(name + ".bias");

        /// <summary>
        /// A LayerNorm over the channels of each voxel, as a GroupNorm of one group of (N, C): Inference Engine's
        /// LayerNormalization skips its GPU dispatch above 65535 rows.
        /// </summary>
        private static FunctionalTensor AffineNorm(GgufWeights w, FunctionalTensor x, string name, bool silu) =>
            Fused.GroupNorm(x, w.Weight(name + ".weight"), w.Weight(name + ".bias"), 1, BlockEps, silu);

        /// <summary>A LayerNorm without weight and bias, as <see cref="AffineNorm"/>.</summary>
        private static FunctionalTensor Norm(FunctionalTensor x, int channels, float eps, bool silu) {
            var ones = new float[channels];
            Array.Fill(ones, 1f);
            return Fused.GroupNorm(x, F.Constant(new TensorShape(channels), ones),
                F.Constant(new TensorShape(channels), new float[channels]), 1, eps, silu);
        }
    }
}
