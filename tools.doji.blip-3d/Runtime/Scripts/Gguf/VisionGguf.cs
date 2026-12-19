using System;
using System.Collections.Generic;
using System.Linq;
using Doji.AI.Transformers;
using Doji.Gguf;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The two vision transformers of the image conditioning in GGUF files: DINOv3 (converted by
    /// tools/convert_dino.py) and the vision tower of Qwen3-VL (an <c>mmproj</c> file of llama.cpp). Their blocks have
    /// the same layers and tensor names (<c>v.blk.i.*</c>).
    /// </summary>
    /// <remarks>
    /// The patches come in as rows of pixel values, so the patch embedding, a convolution with its kernel as stride, is
    /// a matrix product. The rotary embedding comes in as the cos and sin of <see cref="AxialRope"/>, so one graph runs
    /// any image size.
    /// </remarks>
    internal static class VisionGguf {

        public const string DinoArchitecture = "dinov3", QwenArchitecture = "clip", QwenProjector = "qwen3vl_merger";

        /// <summary>The epsilon of torch's <c>F.layer_norm</c>.</summary>
        private const float TorchEps = 1e-5f;

        /// <summary>The epsilon of the mergers of Qwen3-VL.</summary>
        private const float MergerEps = 1e-6f;

        public static VisionConfig DinoConfig(GgufFile file) {
            if (file.Architecture != DinoArchitecture) {
                throw new NotSupportedException($"{file.Path} holds no DINOv3 model (general.architecture is {file.Architecture ?? "missing"}).");
            }
            var config = Config(file, DinoArchitecture);
            config.PrefixTokens = Dim(file, "v.prefix_embd", 0);
            config.RopeTheta = file.GetValue<float>($"{DinoArchitecture}.rope.freq_base");
            config.Merge = 1;
            return config;
        }

        public static VisionConfig QwenConfig(GgufFile file) {
            string projector = file.GetValue("clip.projector_type", "missing");
            if (file.Architecture != QwenArchitecture || projector != QwenProjector) {
                throw new NotSupportedException($"{file.Path} holds no vision tower of Qwen3-VL (general.architecture is {file.Architecture ?? "missing"}, clip.projector_type is {projector}).");
            }
            var config = Config(file, "clip.vision");
            config.RopeTheta = 10000f;
            config.Merge = file.GetValue<int>("clip.vision.spatial_merge_size");
            config.PositionGrid = (int)Math.Round(Math.Sqrt(Dim(file, "v.position_embd.weight", 0)));
            config.OutChannels = Dim(file, "mm.2.weight", 0);
            config.DeepStackLayers = Enumerable.Range(0, config.Blocks).Where(i => file.ContainsTensor($"v.deepstack.{i}.fc1.weight")).ToArray();
            return config;
        }

        private static int Dim(GgufFile file, string name, int axis) => checked((int)file.GetTensor(name).Shape[axis]);

        private static VisionConfig Config(GgufFile file, string prefix) {
            int blocks = 0;
            while (file.ContainsTensor($"v.blk.{blocks}.attn_qkv.weight")) {
                blocks++;
            }
            return new VisionConfig {
                Channels = Dim(file, "v.patch_embd.weight", 0),
                Patch = Dim(file, "v.patch_embd.weight", 2),
                Heads = file.GetValue<int>($"{prefix}.attention.head_count"),
                NormEps = file.GetValue<float>($"{prefix}.attention.layer_norm_epsilon"),
                Blocks = blocks,
                DeepStackLayers = Array.Empty<int>(),
            };
        }

        /// <summary>
        /// DINOv3 as TRELLIS.2's <c>DinoV3FeatureExtractor</c> runs it: the output of the last block through a LayerNorm
        /// without weights, in place of the norm of the model.
        /// </summary>
        /// <remarks>
        /// Inputs: <c>patches</c> (images, patches, 3 · patch²), <c>cos</c> and <c>sin</c> (prefix tokens + patches, head
        /// size). Output <c>tokens</c> (1, images · (prefix tokens + patches), channels): for each image the class
        /// token, the register tokens, then the patches.
        /// </remarks>
        public static ModelFile BuildDino(GgufFile file, VisionConfig config) {
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var patches = graph.AddInput<float>(new DynamicTensorShape(-1, -1, config.PatchValues), "patches");
            var cos = graph.AddInput<float>(new DynamicTensorShape(-1, config.HeadDim), "cos");
            var sin = graph.AddInput<float>(new DynamicTensorShape(-1, config.HeadDim), "sin");

            var h = Embed(w, config, patches, w.Weight("v.patch_embd.weight", config.Channels, config.PatchValues));
            var prefix = w.Weight("v.prefix_embd").Unsqueeze(0) + patches[.., ..1, ..1] * 0f;
            h = Blocks(w, config, F.Concat(new[] { prefix, h }, 1), cos, sin, tanh: false,
                Filled(config.Channels, 1f), Filled(config.Channels, 0f), TorchEps, null);
            graph.AddOutput(h.Reshape(new[] { 1, -1, config.Channels }), "tokens");
            return w.Compile();
        }

        /// <summary>
        /// The vision tower of Qwen3-VL (transformers' <c>Qwen3VLVisionModel</c>) for one image.
        /// </summary>
        /// <remarks>
        /// Inputs, with the patches in blocks of merge x merge: <c>patches</c> (1, N, 3 · patch²), <c>cos</c> and
        /// <c>sin</c> (N, head size), <c>position_indices</c> (4 · N) and <c>position_weights</c> (4, N, 1) the four
        /// entries of the position table around each patch and their bilinear weights. Output <c>features</c>
        /// (1 + DeepStack layers, N / merge², out channels): the image tokens, then the features that the language
        /// model adds after each of its first layers.
        /// </remarks>
        public static ModelFile BuildQwen(GgufFile file, VisionConfig config) {
            int d = config.Channels;
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var patches = graph.AddInput<float>(new DynamicTensorShape(1, -1, config.PatchValues), "patches");
            var cos = graph.AddInput<float>(new DynamicTensorShape(-1, config.HeadDim), "cos");
            var sin = graph.AddInput<float>(new DynamicTensorShape(-1, config.HeadDim), "sin");
            var positionIndices = graph.AddInput<int>(new DynamicTensorShape(-1), "position_indices");
            var positionWeights = graph.AddInput<float>(new DynamicTensorShape(4, -1, 1), "position_weights");

            // The tower embeds two frames of a video at once. An image is both frames, so their weights add up.
            var h = Embed(w, config, patches, w.Weight("v.patch_embd.weight", d, config.PatchValues)
                + w.Weight("v.patch_embd.weight.1", d, config.PatchValues));
            var positions = w.Weight("v.position_embd.weight").IndexSelect(0, positionIndices).Reshape(new[] { 4, -1, d });
            h += F.ReduceSum(positions * positionWeights, 0, keepdim: true);

            int merged = d * config.Merge * config.Merge;
            FunctionalTensor Project(FunctionalTensor x, string fc1, string fc2) => Linear(w, F.Gelu(Linear(w, x, fc1)), fc2);
            var outputs = new List<FunctionalTensor> { null };
            h = Blocks(w, config, h, cos, sin, tanh: true, w.Weight("v.post_ln.weight"), w.Weight("v.post_ln.bias"), MergerEps, (i, x) => {
                if (Array.IndexOf(config.DeepStackLayers, i) >= 0) {
                    string p = $"v.deepstack.{i}.";
                    x = F.LayerNorm(x.Reshape(new[] { 1, -1, merged }), w.Weight(p + "norm.weight"), w.Weight(p + "norm.bias"), MergerEps);
                    outputs.Add(Project(x, p + "fc1", p + "fc2"));
                }
            });
            outputs[0] = Project(h.Reshape(new[] { 1, -1, merged }), "mm.0", "mm.2");
            graph.AddOutput(F.Concat(outputs.ToArray(), 0), "features");
            return w.Compile();
        }

        private static FunctionalTensor Filled(int n, float value) =>
            F.Constant(new Tensor<float>(new TensorShape(n), Enumerable.Repeat(value, n).ToArray()));

        private static FunctionalTensor Linear(GgufWeights w, FunctionalTensor x, string name) =>
            w.MatMul(x, name + ".weight") + w.Weight(name + ".bias");

        private static FunctionalTensor Embed(GgufWeights w, VisionConfig config, FunctionalTensor patches, FunctionalTensor weight) =>
            F.MatMul(patches, weight.Transpose(0, 1)) + w.Weight("v.patch_embd.bias");

        /// <summary>
        /// The pre-norm blocks on tokens (B, N, D), and the LayerNorm after them with the given weights. DINOv3 scales
        /// the output of each sublayer (<c>ls1</c>, <c>ls2</c>), Qwen3-VL does not. <paramref name="blockOutput"/> gets
        /// the output of each block.
        /// </summary>
        /// <remarks>
        /// The output of a sublayer waits, before its bias and scale, until the norm of the next one, which adds it to
        /// the residual stream in the same layer (<see cref="Fused.GatedAddLayerNorm"/>).
        /// </remarks>
        private static FunctionalTensor Blocks(GgufWeights w, VisionConfig config, FunctionalTensor h, FunctionalTensor cos, FunctionalTensor sin,
            bool tanh, FunctionalTensor finalScale, FunctionalTensor finalShift, float finalEps, Action<int, FunctionalTensor> blockOutput) {
            int heads = config.Heads, headDim = config.HeadDim;
            var ones = Filled(config.Channels, 1f);
            FunctionalTensor pending = null, pendingBias = null, pendingScale = null;
            void Pend(FunctionalTensor x, string linear, string scale) {
                pending = w.MatMul(x, linear + ".weight");
                pendingBias = w.Weight(linear + ".bias");
                pendingScale = w.Has(scale) ? w.Weight(scale) : ones;
            }
            FunctionalTensor AddAndNorm(FunctionalTensor scale, FunctionalTensor shift, float eps) {
                if (pending == null) {
                    return F.LayerNorm(h, scale, shift, eps);
                }
                var (sum, normed) = Fused.GatedAddLayerNorm(pending, h, pendingScale, pendingBias, scale, shift, eps);
                h = sum;
                return normed;
            }

            for (int i = 0; i < config.Blocks; i++) {
                string p = $"v.blk.{i}.";
                var x = AddAndNorm(w.Weight(p + "ln1.weight"), w.Weight(p + "ln1.bias"), config.NormEps);
                if (i > 0) {
                    blockOutput?.Invoke(i - 1, h);
                }
                var qkv = Linear(w, x, p + "attn_qkv").Reshape(new[] { 0, 0, 3, heads, headDim });
                var q = Attention.ApplyRotaryPosEmb(qkv[.., .., 0], cos, sin);
                var k = Attention.ApplyRotaryPosEmb(qkv[.., .., 1], cos, sin);
                var v = qkv[.., .., 2].Transpose(1, 2);
                Pend(Attention.ScaledDotProductAttention(q, k, v, null, 1f / MathF.Sqrt(headDim), mergeHeads: true), p + "attn_out", p + "ls1.weight");

                x = AddAndNorm(w.Weight(p + "ln2.weight"), w.Weight(p + "ln2.bias"), config.NormEps);
                x = tanh
                    ? Fused.BiasGeluTanh(w.MatMul(x, p + "ffn_up.weight"), w.Weight(p + "ffn_up.bias"))
                    : F.Gelu(Linear(w, x, p + "ffn_up"));
                Pend(x, p + "ffn_down", p + "ls2.weight");
            }
            var final = AddAndNorm(finalScale, finalShift, finalEps);
            blockOutput?.Invoke(config.Blocks - 1, h);
            return final;
        }

        /// <summary>
        /// The rotary embedding of both models: a quarter of the head rotates by the y and a quarter by the x of each
        /// token, with the frequencies <c>scale / theta^(4 i / head size)</c>, in the layout of <c>rotate_half</c>. The
        /// <paramref name="prefix"/> tokens before them do not rotate.
        /// </summary>
        /// <param name="count">The number of tokens after the prefix.</param>
        /// <param name="position">The (y, x) of each of them.</param>
        public static (Tensor<float> cos, Tensor<float> sin) AxialRope(int prefix, int count, Func<int, (float y, float x)> position,
            int headDim, float theta, float scale) {
            int quarter = headDim / 4;
            var frequencies = new float[quarter];
            for (int i = 0; i < quarter; i++) {
                frequencies[i] = scale / MathF.Pow(theta, 4f * i / headDim);
            }
            var cos = new float[(prefix + count) * headDim];
            var sin = new float[cos.Length];
            Array.Fill(cos, 1f, 0, prefix * headDim);
            for (int n = 0; n < count; n++) {
                var (y, x) = position(n);
                int row = (prefix + n) * headDim;
                for (int i = 0; i < 2 * quarter; i++) {
                    float angle = (i < quarter ? y : x) * frequencies[i % quarter];
                    cos[row + i] = cos[row + i + 2 * quarter] = MathF.Cos(angle);
                    sin[row + i] = sin[row + i + 2 * quarter] = MathF.Sin(angle);
                }
            }
            var shape = new TensorShape(prefix + count, headDim);
            return (new Tensor<float>(shape, cos), new Tensor<float>(shape, sin));
        }
    }

    /// <summary>The shapes of a vision transformer, read from its GGUF file.</summary>
    internal sealed class VisionConfig {
        public int Channels { get; set; }
        public int Heads { get; set; }
        public int HeadDim => Channels / Heads;
        public int Blocks { get; set; }
        /// <summary>The side of a patch in pixels.</summary>
        public int Patch { get; set; }
        /// <summary>The number of values of a patch: its pixels times 3 channels.</summary>
        public int PatchValues => 3 * Patch * Patch;
        public float NormEps { get; set; }
        public float RopeTheta { get; set; }
        /// <summary>The class and register tokens of DINOv3.</summary>
        public int PrefixTokens { get; set; }
        /// <summary>The side of the blocks of patches that become one token of the language model.</summary>
        public int Merge { get; set; }
        /// <summary>The side of the learned position table of Qwen3-VL.</summary>
        public int PositionGrid { get; set; }
        /// <summary>The hidden size of the language model.</summary>
        public int OutChannels { get; set; }
        public int[] DeepStackLayers { get; set; }
    }
}
