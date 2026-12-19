using System;
using System.Linq;
using Doji.AI.Transformers;
using Doji.Gguf;
using Unity.InferenceEngine;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The networks of one BLIP-3D tower in a GGUF file: the TRELLIS.2 flow (<c>flow.*</c>), the xf2 connector
    /// (<c>connector.*</c>) and the view codes (<c>views.table</c>), with the names of blip3d's <c>Blip3DTower</c>.
    /// The tensors stay in the file until a worker needs them. Quantized linear weights stay in their blocks on the
    /// device (<see cref="GgufWeights"/>).
    /// </summary>
    /// <remarks>
    /// The config comes from the tensor shapes, except the kind of tower (<c>blip3d.tower</c>) and the grid of the
    /// sparse structure flow (<c>blip3d.resolution</c>), which the file stores. All arithmetic is float32.
    /// </remarks>
    internal static class TowerGguf {

        public const string Architecture = "blip3d";

        /// <summary>The epsilon of TRELLIS.2's LayerNorm32 and of the norms in its blocks.</summary>
        private const float BlockEps = 1e-6f;
        /// <summary>The epsilon of torch's <c>F.layer_norm</c> and <c>nn.LayerNorm</c> defaults.</summary>
        private const float TorchEps = 1e-5f;

        public static TowerConfig Config(GgufFile file) {
            if (file.Architecture != Architecture) {
                throw new ArgumentException($"{file.Path} holds no BLIP-3D tower (general.architecture is {file.Architecture ?? "missing"}).");
            }
            int Dim(string name, int axis) => checked((int)file.GetTensor(name).Shape[axis]);
            var config = new TowerConfig {
                Kind = ParseKind(file.GetValue<string>("blip3d.tower")),
                Resolution = file.GetValue("blip3d.resolution", 0),
                InChannels = Dim("flow.input_layer.weight", 1),
                OutChannels = Dim("flow.out_layer.weight", 0),
                ModelChannels = Dim("flow.input_layer.weight", 0),
                CondChannels = Dim("flow.blocks.0.cross_attn.to_kv.weight", 1),
                Heads = Dim("flow.blocks.0.self_attn.q_rms_norm.gamma", 0),
                MlpChannels = Dim("flow.blocks.0.mlp.mlp.0.weight", 0),
                Blocks = Count(file, "flow.blocks.{0}.modulation"),
                FrequencyChannels = Dim("flow.t_embedder.mlp.0.weight", 1),
                ConnectorInChannels = Dim("connector.in_proj.weight", 1),
                ConnectorChannels = Dim("connector.in_proj.weight", 0),
                ConnectorHeads = Dim("connector.in_proj.weight", 0) / Dim("connector.blocks.0.q_norm.weight", 0),
                ConnectorBlocks = Count(file, "connector.blocks.{0}.qkv.weight"),
                PatchLattice = (int)Math.Round(Math.Sqrt(Dim("connector.patch_code", 0))),
                Views = Dim("views.table", 0),
            };
            if (config.ConnectorChannels != config.CondChannels) {
                throw new NotSupportedException($"{file.Path}: the connector gives {config.ConnectorChannels} channels, the flow reads {config.CondChannels}.");
            }
            if (config.Kind == TowerKind.SparseStructure && config.Resolution <= 0) {
                throw new ArgumentException($"{file.Path} has no blip3d.resolution for its sparse structure flow.");
            }
            return config;
        }

        private static TowerKind ParseKind(string kind) => kind switch {
            "ss" => TowerKind.SparseStructure,
            "shape" => TowerKind.Shape,
            "tex" => TowerKind.Texture,
            _ => throw new NotSupportedException($"Unknown BLIP-3D tower {kind}."),
        };

        private static int Count(GgufFile file, string format) {
            int count = 0;
            while (file.ContainsTensor(string.Format(format, count))) {
                count++;
            }
            return count;
        }

        private static FunctionalTensor Ones(int n) => F.Constant(new Tensor<float>(new TensorShape(n), Enumerable.Repeat(1f, n).ToArray()));
        private static FunctionalTensor Zeros(int n) => F.Constant(new Tensor<float>(new TensorShape(n), new float[n]));
        private static FunctionalTensor Silu(FunctionalTensor x) => x * F.Sigmoid(x);

        /// <summary>A linear layer with its bias: <c>x Wᵀ + b</c>.</summary>
        private static FunctionalTensor Linear(GgufWeights w, FunctionalTensor x, string name) =>
            w.MatMul(x, name + ".weight") + w.Weight(name + ".bias");

        /// <summary>A linear layer with its bias, then GELU with the tanh approximation, in one layer.</summary>
        private static FunctionalTensor LinearGelu(GgufWeights w, FunctionalTensor x, string name) =>
            Fused.BiasGeluTanh(w.MatMul(x, name + ".weight"), w.Weight(name + ".bias"));

        #region Connector

        /// <summary>
        /// The conditioning of one record, as blip3d's <c>cond_uncond</c> computes it at evaluation (float32): the
        /// conditional tokens, and the unconditional ones of CFG (Qwen hidden states and DINO tokens zeroed).
        /// </summary>
        /// <remarks>
        /// Inputs: <c>qwen</c> (1, T, in), <c>qwen_mask</c> (1, 1, 1, T) added to the scores of the connector (0 for
        /// kept tokens, a large negative value for structural ones), <c>kept</c> (T kept) the indices
        /// of the kept Qwen tokens. With <paramref name="image"/>: <c>qwen_rc</c> (1, T, 2) the cell centre of each
        /// image token and <c>qwen_rc_weight</c> (1, T, 1) 1 for image tokens and 0 elsewhere, <c>dino</c> (1, K, C)
        /// and <c>dino_views</c> (K). With <paramref name="multiview"/> also <c>qwen_views</c> (T) the view of each
        /// token (0 for others) and <c>qwen_views_weight</c> (1, T, 1) 1 for image tokens. Outputs <c>cond</c>
        /// (2, K + T kept, C), the conditional then the unconditional tokens, each the DINO tokens then the kept Qwen
        /// tokens; and <c>cond_first</c> (1, K + T kept, C), the conditional tokens alone.
        /// </remarks>
        public static ModelFile BuildConditioning(GgufFile file, bool image, bool multiview) {
            var config = Config(file);
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            int dim = config.ConnectorChannels;
            var qwen = graph.AddInput<float>(new DynamicTensorShape(1, -1, config.ConnectorInChannels), "qwen");
            var mask = graph.AddInput<float>(new DynamicTensorShape(1, 1, 1, -1), "qwen_mask");
            // The CFG pair as a batch of 2: keep 1, then 0 (the CFG drop).
            var keep = F.Constant(new Tensor<float>(new TensorShape(2, 1, 1), new[] { 1f, 0f }));
            var kept = graph.AddInput<int>(new DynamicTensorShape(-1), "kept");
            FunctionalTensor rc = null, rcWeight = null, dino = null, dinoViews = null, qwenViews = null, qwenViewsWeight = null;
            if (image) {
                rc = graph.AddInput<float>(new DynamicTensorShape(1, -1, 2), "qwen_rc");
                rcWeight = graph.AddInput<float>(new DynamicTensorShape(1, -1, 1), "qwen_rc_weight");
                dino = graph.AddInput<float>(new DynamicTensorShape(1, -1, dim), "dino");
                dinoViews = graph.AddInput<int>(new DynamicTensorShape(-1), "dino_views");
                if (multiview) {
                    qwenViews = graph.AddInput<int>(new DynamicTensorShape(-1), "qwen_views");
                    qwenViewsWeight = graph.AddInput<float>(new DynamicTensorShape(1, -1, 1), "qwen_views_weight");
                }
            }

            var cq = Connector(w, config, qwen * keep, mask);
            var table = image ? w.Weight("views.table") : null;
            if (qwenViews != null) {
                cq += table.IndexSelect(0, qwenViews).Unsqueeze(0) * qwenViewsWeight;
            }
            if (rc != null) {
                cq += PatchCode(w.Weight("connector.patch_code"), config.PatchLattice, rc) * rcWeight;
            }
            var seg = w.Weight("connector.seg_code");
            cq += seg[1];
            cq = cq.IndexSelect(1, kept);
            var cond = cq;
            if (dino != null) {
                var ds = dino + table.IndexSelect(0, dinoViews).Unsqueeze(0);
                ds = (ds + seg[0]) * keep;
                cond = F.Concat(new[] { ds, cq }, 1);
            }
            graph.AddOutput(cond, "cond");
            graph.AddOutput(cond[..1], "cond_first");
            return w.Compile();
        }

        /// <summary>
        /// blip3d's xf2 connector: in_proj, pre-norm blocks with QK LayerNorm and a key-padding mask, output LayerNorm.
        /// </summary>
        private static FunctionalTensor Connector(GgufWeights w, TowerConfig config, FunctionalTensor hidden, FunctionalTensor mask) {
            int dim = config.ConnectorChannels, heads = config.ConnectorHeads, headDim = dim / heads;
            var x = Linear(w, hidden, "connector.in_proj");
            for (int b = 0; b < config.ConnectorBlocks; b++) {
                string p = $"connector.blocks.{b}.";
                var h = F.LayerNorm(x, w.Weight(p + "norm1.weight"), w.Weight(p + "norm1.bias"), TorchEps);
                var qkv = Linear(w, h, p + "qkv").Reshape(new[] { 0, 0, 3, heads, headDim });
                FunctionalTensor Part(int i) => qkv[.., .., i].Transpose(1, 2);
                var q = F.LayerNorm(Part(0), w.Weight(p + "q_norm.weight"), w.Weight(p + "q_norm.bias"), TorchEps);
                var k = F.LayerNorm(Part(1), w.Weight(p + "k_norm.weight"), w.Weight(p + "k_norm.bias"), TorchEps);
                var o = Attention.ScaledDotProductAttention(q, k, Part(2), mask, 1f / MathF.Sqrt(headDim), mergeHeads: true);
                x += Linear(w, o, p + "proj");
                h = F.LayerNorm(x, w.Weight(p + "norm2.weight"), w.Weight(p + "norm2.bias"), TorchEps);
                x += Linear(w, LinearGelu(w, h, p + "mlp.0"), p + "mlp.2");
            }
            return F.LayerNorm(x, w.Weight("connector.out_norm.weight"), w.Weight("connector.out_norm.bias"), TorchEps);
        }

        /// <summary>
        /// blip3d's <c>add_patch_code</c> without the mask: the bilinear sample (align_corners=False) of the
        /// lattice × lattice table at each token's (row, col).
        /// </summary>
        private static FunctionalTensor PatchCode(FunctionalTensor table, int lattice, FunctionalTensor rc) {
            var y = F.Clamp(rc[.., .., ..1] * lattice - 0.5f, 0f, lattice - 1);
            var x = F.Clamp(rc[.., .., 1..] * lattice - 0.5f, 0f, lattice - 1);
            var y0f = F.Floor(y);
            var x0f = F.Floor(x);
            var y0 = y0f.Type(DataType.Int);
            var x0 = x0f.Type(DataType.Int);
            var y1 = F.Clamp(y0 + 1, 0, lattice - 1);
            var x1 = F.Clamp(x0 + 1, 0, lattice - 1);
            var wy = y - y0f;
            var wx = x - x0f;
            FunctionalTensor At(FunctionalTensor r, FunctionalTensor c) => table.IndexSelect(0, (r * lattice + c).Reshape(new[] { -1 })).Unsqueeze(0);
            return At(y0, x0) * (1f - wy) * (1f - wx) + At(y1, x0) * wy * (1f - wx)
                 + At(y0, x1) * (1f - wy) * wx + At(y1, x1) * wy * wx;
        }

        #endregion

        #region Flow

        /// <summary>
        /// The TRELLIS.2 <c>SparseStructureFlowModel</c>: the velocity of the dense latent grid.
        /// </summary>
        /// <remarks>
        /// Inputs: <c>x</c> (1, in, r, r, r), <c>t</c> (1) the timestep times 1000, <c>cond</c> (B, T, C). With B = 2
        /// (the conditional and the unconditional tokens), the model runs both CFG passes at once on the same x.
        /// Output <c>velocity</c> (B, out, r, r, r).
        /// </remarks>
        public static ModelFile BuildSparseStructureFlow(GgufFile file) {
            var config = Config(file);
            if (config.Kind != TowerKind.SparseStructure) {
                throw new ArgumentException($"{file.Path} holds the {config.Kind} tower, not the sparse structure tower.");
            }
            int r = config.Resolution, tokens = r * r * r;
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var x = graph.AddInput<float>(new DynamicTensorShape(1, config.InChannels, r, r, r), "x");
            var t = graph.AddInput<float>(new DynamicTensorShape(1), "t");
            var cond = graph.AddInput<float>(new DynamicTensorShape(-1, -1, config.CondChannels), "cond");

            var h = x.Reshape(new[] { 1, config.InChannels, tokens }).Transpose(1, 2);
            h = Linear(w, h, "flow.input_layer");
            // Broadcast to the batch of the conditioning, so that every block works on (B, tokens, channels).
            h += cond[.., ..1, ..1] * 0f;
            var (cos, sin) = Rope(GridCoords(r), config.HeadDim);
            h = Blocks(w, config, h, t, cond, cos, sin);
            h = Linear(w, h, "flow.out_layer");
            graph.AddOutput(h.Transpose(1, 2).Reshape(new[] { -1, config.OutChannels, r, r, r }), "velocity");
            return w.Compile();
        }

        /// <summary>
        /// The TRELLIS.2 <c>SLatFlowModel</c> of the shape and texture towers: the velocity of the features of the
        /// occupied voxels. One batch element is one sparse tensor, so its full attention is the attention over all
        /// voxels, and the blocks are those of the sparse structure flow.
        /// </summary>
        /// <remarks>
        /// Inputs: <c>x</c> (1, N, in) the features of the voxels, <c>coords</c> (N, 3) their (i, j, k) as float,
        /// <c>t</c> (1) the timestep times 1000, <c>cond</c> (B, T, C). With B = 2 (the conditional and the
        /// unconditional tokens), the model runs both CFG passes at once on the same x. Output <c>velocity</c>
        /// (B, N, out).
        /// </remarks>
        public static ModelFile BuildStructuredLatentFlow(GgufFile file) {
            var config = Config(file);
            if (config.Kind == TowerKind.SparseStructure) {
                throw new ArgumentException($"{file.Path} holds the sparse structure tower, which has a dense flow.");
            }
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            // The texture flow reads the noisy texture latent and, after it, the shape latent of the same voxels.
            bool texture = config.Kind == TowerKind.Texture;
            var x = graph.AddInput<float>(new DynamicTensorShape(1, -1, texture ? config.OutChannels : config.InChannels), "x");
            var shape = texture ? graph.AddInput<float>(new DynamicTensorShape(1, -1, config.InChannels - config.OutChannels), "shape") : null;
            var coords = graph.AddInput<float>(new DynamicTensorShape(-1, 3), "coords");
            var t = graph.AddInput<float>(new DynamicTensorShape(1), "t");
            var cond = graph.AddInput<float>(new DynamicTensorShape(-1, -1, config.CondChannels), "cond");

            var h = Linear(w, texture ? F.Concat(new[] { x, shape }, -1) : x, "flow.input_layer");
            h += cond[.., ..1, ..1] * 0f;
            var (cos, sin) = Rope(coords, config.HeadDim);
            h = Blocks(w, config, h, t, cond, cos, sin);
            graph.AddOutput(Linear(w, h, "flow.out_layer"), "velocity");
            return w.Compile();
        }

        /// <summary>
        /// The time embedding, the shared adaLN modulation and the <c>ModulatedTransformerCrossBlock</c>s of a
        /// TRELLIS.2 flow, on tokens (B, N, D), and the final LayerNorm (no affine parameters) of the flow.
        /// </summary>
        /// <remarks>
        /// The output of each sublayer waits, before its bias and gate, until the norm of the next sublayer, which
        /// adds it to the residual stream in the same layer (<see cref="Fused.GatedAddLayerNorm"/>). The queries, keys
        /// and values get their bias, norm, RoPE and transpose in one layer (<see cref="Attention.ProjectedHeads"/>).
        /// </remarks>
        private static FunctionalTensor Blocks(GgufWeights w, TowerConfig config, FunctionalTensor h, FunctionalTensor t,
            FunctionalTensor cond, FunctionalTensor cos, FunctionalTensor sin) {
            int d = config.ModelChannels, heads = config.Heads, headDim = config.HeadDim;
            float scale = 1f / MathF.Sqrt(headDim);

            // TimestepEmbedder: cat(cos, sin) of t * exp(-ln(10000) i / half), then Linear, SiLU, Linear.
            int half = config.FrequencyChannels / 2;
            var exponents = F.Constant(new Tensor<float>(new TensorShape(1, half),
                Enumerable.Range(0, half).Select(i => (float)Math.Exp(-Math.Log(10000.0) * i / half)).ToArray()));
            var angles = t.Unsqueeze(-1) * exponents;
            var temb = F.Concat(new[] { F.Cos(angles), F.Sin(angles) }, -1);
            temb = Linear(w, Silu(Linear(w, temb, "flow.t_embedder.mlp.0")), "flow.t_embedder.mlp.2");
            var mod = Linear(w, Silu(temb), "flow.adaLN_modulation.1");

            var ones = Ones(d);
            var zeros = Zeros(d);
            // One part of a joint projection as (B, heads, tokens, head size). The norm is TRELLIS.2's MultiHeadRMSNorm:
            // F.normalize(x) * gamma * sqrt(head size), which is RMSNorm with gamma.
            FunctionalTensor Heads(FunctionalTensor x, string linear, int part, int parts, string norm = null,
                FunctionalTensor ropeCos = null, FunctionalTensor ropeSin = null) =>
                Attention.ProjectedHeads(x, w.Weight(linear + ".bias"), part, parts, heads, norm == null ? null : w.Weight(norm), ropeCos, ropeSin);

            // The output of the last sublayer before its bias and gate, which the next norm adds to h.
            FunctionalTensor pending = null, pendingBias = null, pendingGate = null;
            FunctionalTensor AddAndNorm(FunctionalTensor normScale, FunctionalTensor normShift, float eps) {
                if (pending == null) {
                    return F.LayerNorm(h, ones, zeros, eps) * normScale + normShift;
                }
                var (sum, normed) = Fused.GatedAddLayerNorm(pending, h, pendingGate, pendingBias, normScale, normShift, eps);
                h = sum;
                pending = null;
                return normed;
            }
            void Pend(FunctionalTensor x, string linear, FunctionalTensor gate) {
                pending = w.MatMul(x, linear + ".weight");
                pendingBias = w.Weight(linear + ".bias");
                pendingGate = gate;
            }

            for (int b = 0; b < config.Blocks; b++) {
                string p = $"flow.blocks.{b}.";
                var m = (mod + w.Weight(p + "modulation")).Unsqueeze(1);
                FunctionalTensor Chunk(int i) => m[.., .., (i * d)..((i + 1) * d)];

                // Self attention with QK RMSNorm and RoPE.
                var n = AddAndNorm(Chunk(1) + 1f, Chunk(0), BlockEps);
                string linear = p + "self_attn.to_qkv";
                var qkv = w.MatMul(n, linear + ".weight");
                var q = Heads(qkv, linear, 0, 3, p + "self_attn.q_rms_norm.gamma", cos, sin);
                var k = Heads(qkv, linear, 1, 3, p + "self_attn.k_rms_norm.gamma", cos, sin);
                var v = Heads(qkv, linear, 2, 3);
                var o = Attention.ScaledDotProductAttention(q, k, v, null, scale, mergeHeads: true);
                Pend(o, p + "self_attn.to_out", Chunk(2));

                // Cross attention to the conditioning, with QK RMSNorm, no modulation.
                n = AddAndNorm(w.Weight(p + "norm2.weight"), w.Weight(p + "norm2.bias"), BlockEps);
                q = Heads(w.MatMul(n, p + "cross_attn.to_q.weight"), p + "cross_attn.to_q", 0, 1, p + "cross_attn.q_rms_norm.gamma");
                linear = p + "cross_attn.to_kv";
                var kv = w.MatMul(cond, linear + ".weight");
                k = Heads(kv, linear, 0, 2, p + "cross_attn.k_rms_norm.gamma");
                v = Heads(kv, linear, 1, 2);
                o = Attention.ScaledDotProductAttention(q, k, v, null, scale, mergeHeads: true);
                Pend(o, p + "cross_attn.to_out", ones);

                // Feedforward.
                n = AddAndNorm(Chunk(4) + 1f, Chunk(3), BlockEps);
                Pend(LinearGelu(w, n, p + "mlp.mlp.0"), p + "mlp.mlp.2", Chunk(5));
            }
            // The final norm of the flow, with torch's default epsilon.
            return AddAndNorm(ones, zeros, TorchEps);
        }

        /// <summary>The (i, j, k) of each cell of an r³ grid in row-major order, as a meshgrid with indexing='ij'.</summary>
        private static float[] GridCoords(int r) {
            var coords = new float[r * r * r * 3];
            int n = 0;
            for (int i = 0; i < r; i++) {
                for (int j = 0; j < r; j++) {
                    for (int k = 0; k < r; k++) {
                        coords[n++] = i;
                        coords[n++] = j;
                        coords[n++] = k;
                    }
                }
            }
            return coords;
        }

        /// <summary>
        /// TRELLIS.2's <c>RotaryPositionEmbedder</c> with 3 axes: head size / 2 / 3 frequencies 10000^(-f / that) per
        /// axis, axis after axis, then pairs with phase 0 up to head size / 2. Returns cos and sin of each pair, each
        /// repeated for both values of the pair: (tokens, head size), as <see cref="Attention.ApplyRotaryPosEmb"/>
        /// takes them with neighbor pairs.
        /// </summary>
        internal static (FunctionalTensor cos, FunctionalTensor sin) Rope(float[] coords, int headDim) {
            int tokens = coords.Length / 3, pairs = headDim / 2, perAxis = pairs / 3;
            var cos = new float[tokens * headDim];
            var sin = new float[tokens * headDim];
            for (int n = 0; n < tokens; n++) {
                for (int p = 0; p < pairs; p++) {
                    double angle = 0;
                    if (p < 3 * perAxis) {
                        int axis = p / perAxis, f = p % perAxis;
                        // float32 as torch: freqs = 1 / 10000^(f / perAxis), outer product with the coordinate.
                        float freq = 1f / MathF.Pow(10000f, (float)f / perAxis);
                        angle = coords[n * 3 + axis] * freq;
                    }
                    float c = MathF.Cos((float)angle), s = MathF.Sin((float)angle);
                    cos[n * headDim + 2 * p] = cos[n * headDim + 2 * p + 1] = c;
                    sin[n * headDim + 2 * p] = sin[n * headDim + 2 * p + 1] = s;
                }
            }
            var shape = new TensorShape(tokens, headDim);
            return (F.Constant(new Tensor<float>(shape, cos)), F.Constant(new Tensor<float>(shape, sin)));
        }

        /// <summary>
        /// <see cref="Rope(float[], int)"/> in the graph, for the coordinates of the voxels (N, 3): TRELLIS.2's
        /// <c>SparseRotaryPositionEmbedder</c>. The angles are the product of the coordinates with a (3, pairs) table
        /// that holds each frequency in the row of its axis. Each angle is one product and zeros, so it is the float32
        /// product of torch's outer product.
        /// </summary>
        private static (FunctionalTensor cos, FunctionalTensor sin) Rope(FunctionalTensor coords, int headDim) {
            int pairs = headDim / 2, perAxis = pairs / 3;
            var table = new float[3 * pairs];
            for (int p = 0; p < 3 * perAxis; p++) {
                int axis = p / perAxis, f = p % perAxis;
                table[axis * pairs + p] = 1f / MathF.Pow(10000f, (float)f / perAxis);
            }
            var angles = F.MatMul(coords, F.Constant(new Tensor<float>(new TensorShape(3, pairs), table))).Unsqueeze(-1);
            // Each angle for both values of its pair, as Attention.ApplyRotaryPosEmb takes them with neighbor pairs.
            angles = F.Concat(new[] { angles, angles }, -1).Reshape(new[] { -1, headDim });
            return (F.Cos(angles), F.Sin(angles));
        }

        #endregion
    }

    public enum TowerKind {
        SparseStructure,
        Shape,
        Texture,
    }

    /// <summary>The shapes of one BLIP-3D tower, read from its GGUF file.</summary>
    public sealed class TowerConfig {
        public TowerKind Kind { get; set; }
        /// <summary>The side of the dense grid of the sparse structure flow (16), 0 for the other towers.</summary>
        public int Resolution { get; set; }
        public int InChannels { get; set; }
        public int OutChannels { get; set; }
        public int ModelChannels { get; set; }
        public int CondChannels { get; set; }
        public int Heads { get; set; }
        public int HeadDim => ModelChannels / Heads;
        public int MlpChannels { get; set; }
        public int Blocks { get; set; }
        public int FrequencyChannels { get; set; }
        public int ConnectorInChannels { get; set; }
        public int ConnectorChannels { get; set; }
        public int ConnectorHeads { get; set; }
        public int ConnectorBlocks { get; set; }
        public int PatchLattice { get; set; }
        public int Views { get; set; }

    }
}
