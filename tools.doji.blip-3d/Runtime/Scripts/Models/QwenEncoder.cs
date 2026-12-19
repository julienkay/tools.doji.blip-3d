using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using Doji.AI.ModelHub;
using Doji.AI.Transformers;
using Doji.Downloads;
using Doji.Gguf;
using Unity.InferenceEngine;
using Unity.Mathematics;
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The Qwen3-VL-2B-Instruct encoder of the conditioning: the last hidden states of its language model, after the
    /// final norm, for a caption or for images (<see cref="QwenVisionEncoder"/>) in BLIP-3D's prompt.
    /// </summary>
    /// <remarks>
    /// The model is the language model in a GGUF file of llama.cpp (architecture <c>qwen3vl</c>), for example
    /// <see cref="DefaultFile"/> of <see cref="DefaultModelId"/>. Its LM head never runs.
    /// </remarks>
    public sealed class QwenEncoder : ModelRunner {

        /// <summary>The official GGUF files of Qwen3-VL-2B-Instruct.</summary>
        public const string DefaultModelId = "Qwen/Qwen3-VL-2B-Instruct-GGUF";

        /// <summary>
        /// The language model in Q4_K_M. Its hidden states differ from those of Q8_0 by about 9 % per token, and the
        /// sparse structure stage gives the same shape from them.
        /// </summary>
        public const string DefaultFile = "Qwen3VL-2B-Instruct-Q4_K_M.gguf";

        /// <summary>blip3d's <c>PREFIX</c>, before every prompt.</summary>
        private const string Prefix = "[3D Gen] ";

        /// <summary>blip3d's <c>IMAGE_INSTRUCTION</c>, after the images.</summary>
        private const string ImageInstruction = "\nReconstruct this object in 3D.";

        private const string ImageToken = "<|image_pad|>";

        /// <summary>
        /// blip3d's <c>TEXT_TEMPLATES</c>. Training picked one per caption; generation uses
        /// the first.
        /// </summary>
        public static readonly IReadOnlyList<string> TextTemplates = new[] {
            "Generate a 3D asset: {0}", "Create a 3D model of: {0}", "Make this in 3D: {0}",
        };

        /// <summary>
        /// The tokens that never condition the flows, as blip3d's <c>_STRUCTURAL</c>. The ids of the roles
        /// <c>user</c> and <c>assistant</c> are removed too, also inside a caption.
        /// </summary>
        private static readonly string[] StructuralTokens = {
            "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<think>", "</think>",
        };

        /// <summary>The tokenizer of the model, from its GGUF file.</summary>
        public PreTrainedTokenizerBase Tokenizer => _tokenizer.Value;

        private readonly Lazy<PreTrainedTokenizerBase> _tokenizer;
        private readonly Lazy<HashSet<int>> _structural;
        private readonly Lazy<int> _imageToken;
        private readonly int _deepStackLayers;
        private readonly int _hiddenSize;

        private QwenEncoder(GgufFile file, BackendType backend) : base(Build(file), backend, layersPerFrame: 100) {
            _deepStackLayers = DeepStackLayers(file);
            _hiddenSize = LlamaGguf.Config(file).HiddenSize;
            _tokenizer = new(() => GgufTokenizer.Load(file));
            _structural = new(StructuralIds);
            _imageToken = new(() => Tokenizer.ConvertTokensToIds(ImageToken) ?? throw new NotSupportedException($"{file.Path} has no {ImageToken} token."));
        }

        private HashSet<int> StructuralIds() {
            var ids = new HashSet<int>();
            foreach (string token in StructuralTokens) {
                if (Tokenizer.ConvertTokensToIds(token) is int id && id >= 0) {
                    ids.Add(id);
                }
            }
            foreach (string role in new[] { "user", "assistant" }) {
                ids.UnionWith(Tokenizer.Encode(role, addSpecialTokens: false).InputIds);
            }
            return ids;
        }

        /// <summary>Whether the token <paramref name="id"/> conditions the flows: all but the structural ones do.</summary>
        internal bool Conditions(int id) => !_structural.Value.Contains(id);

        /// <summary>The number of layers after which the language model adds features of the images.</summary>
        private static int DeepStackLayers(GgufFile file) => file.GetValue($"{file.Architecture}.n_deepstack_layers", 0);

        /// <summary>
        /// The graph: the hidden states after the final norm, at the token indices of the input <c>kept</c>.
        /// </summary>
        /// <remarks>
        /// The other inputs, for T tokens: <c>input_ids</c> (1, T), <c>positions</c> (T, 3) the positions of the
        /// multimodal rotary embedding, <c>text_weight</c> (1, T, 1) 0 for image tokens and 1 for others, <c>features</c>
        /// as <see cref="QwenImageFeatures.Features"/>, and <c>feature_rows</c> (T) the row of each token in them, 0 for
        /// text. A caption runs with the zero row alone.
        /// </remarks>
        private static ModelFile Build(GgufFile file) {
            var config = LlamaGguf.Config(file);
            int deepStack = DeepStackLayers(file);
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var inputIds = graph.AddInput<int>(new DynamicTensorShape(1, -1), "input_ids");
            var kept = graph.AddInput<int>(new DynamicTensorShape(-1), "kept");
            var positions = graph.AddInput<float>(new DynamicTensorShape(-1, 3), "positions");
            var textWeight = graph.AddInput<float>(new DynamicTensorShape(1, -1, 1), "text_weight");
            var features = graph.AddInput<float>(new DynamicTensorShape(1 + deepStack, -1, config.HiddenSize), "features");
            var rows = graph.AddInput<int>(new DynamicTensorShape(-1), "feature_rows");
            FunctionalTensor Features(int i) => features[i..(i + 1)].IndexSelect(1, rows);
            var vision = new LlamaGguf.VisionInputs {
                Positions = positions,
                TextWeight = textWeight,
                Embeddings = Features(0),
                DeepStack = Enumerable.Range(1, deepStack).Select(Features).ToArray(),
            };
            var hidden = LlamaGguf.HiddenStates(w, config, inputIds, F.OnesLike(inputIds), config.NumHiddenLayers, vision: vision)[^1];
            graph.AddOutput(F.IndexSelect(hidden, 1, kept), "qwen");
            return w.Compile();
        }

        /// <summary>Reshapes move their buffer instead of copying it, where they are its last reader.</summary>
        protected override ModelOptimizations Optimizations => new ModelOptimizations { ZeroCopyReshape = true };

        /// <summary>Opens the encoder in the GGUF file at <paramref name="path"/>.</summary>
        public static QwenEncoder FromGguf(string path, BackendType backend = BackendType.GPUCompute) {
            var file = GgufFile.Open(path);
            if (file.Architecture != "qwen3vl") {
                throw new NotSupportedException($"{path} is a model of architecture '{file.Architecture}', not the Qwen3-VL language model (qwen3vl).");
            }
            return new QwenEncoder(file, backend);
        }

        /// <summary>
        /// Opens the encoder from a GGUF file of a Hugging Face repository that AI Model Hub has already downloaded.
        /// </summary>
        public static QwenEncoder FromSingleFile(string modelId = DefaultModelId, string ggufFile = DefaultFile,
            BackendType backend = BackendType.GPUCompute) {
            return FromGguf(Hub.GetFilePath(modelId, ggufFile), backend);
        }

        /// <summary>
        /// Opens the encoder from a GGUF file of a Hugging Face repository through AI Model Hub, which downloads it the
        /// first time.
        /// </summary>
        public static async Task<QwenEncoder> FromSingleFileAsync(string modelId = DefaultModelId, string ggufFile = DefaultFile,
            BackendType backend = BackendType.GPUCompute, IProgress<DownloadProgress> progress = null,
            CancellationToken cancellationToken = default) {
            string path = await Hub.GetFilePathAsync(modelId, ggufFile, progress, cancellationToken);
            return FromGguf(path, backend);
        }

        /// <summary>
        /// The chat text of a caption: BLIP-3D's prompt in one user turn of the chat template of Qwen3-VL, with the
        /// generation prompt and no system message, as blip3d's <c>chat_text</c>.
        /// </summary>
        public static string ChatText(string caption, int template = 0) {
            string prompt = Prefix + string.Format(TextTemplates[template % TextTemplates.Count], caption);
            return $"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";
        }

        /// <summary>
        /// The token ids of <see cref="ChatText"/>, and the indices of the tokens that condition the flows: all but
        /// the structural ones.
        /// </summary>
        public (int[] ids, int[] kept) Tokenize(string caption, int template = 0) {
            int[] ids = Tokenizer.Encode(ChatText(caption, template)).InputIds.ToArray();
            int[] kept = Enumerable.Range(0, ids.Length).Where(i => Conditions(ids[i])).ToArray();
            return (ids, kept);
        }

        /// <summary>
        /// The conditioning record of <paramref name="caption"/>: the hidden states of the kept tokens, (1, K, 2048).
        /// The caller owns <see cref="ConditionRecord.Qwen"/> and disposes it.
        /// </summary>
        public async Task<ConditionRecord> EncodeTextAsync(string caption, int template = 0, bool sync = false) {
            var (ids, kept) = Tokenize(caption, template);
            using var none = new Tensor<float>(new TensorShape(1 + _deepStackLayers, 1, _hiddenSize));
            return ConditionRecord.ForText(await RunAsync(new Prompt(ids, _imageToken.Value, Array.Empty<int2>()), none, kept, sync));
        }

        /// <summary>
        /// The chat text of <paramref name="images"/> images: an image block for each, then BLIP-3D's instruction, as
        /// blip3d's <c>image_prompt</c>. Each block has one image token, which stands for all tokens of its image.
        /// </summary>
        internal static string ImageChatText(int images) {
            string blocks = string.Concat(Enumerable.Repeat($"<|vision_start|>{ImageToken}<|vision_end|>", images));
            return $"<|im_start|>user\n{Prefix}{blocks}{ImageInstruction}<|im_end|>\n<|im_start|>assistant\n";
        }

        /// <summary>The prompt of images with token grids of the given (rows, columns).</summary>
        internal Prompt ImagePrompt(int2[] grids) {
            var ids = new List<int>();
            int image = 0;
            foreach (int id in Tokenizer.Encode(ImageChatText(grids.Length)).InputIds) {
                int count = id == _imageToken.Value ? grids[image].x * grids[image++].y : 1;
                ids.AddRange(Enumerable.Repeat(id, count));
            }
            return new Prompt(ids.ToArray(), _imageToken.Value, grids);
        }

        /// <summary>
        /// The conditioning record of images: the hidden states of all tokens of BLIP-3D's image prompt, with the DINO
        /// tokens of the same images (<see cref="DinoEncoder.EncodeAsync"/>). The caller owns
        /// <see cref="ConditionRecord.Qwen"/> and <see cref="ConditionRecord.Dino"/> and disposes them.
        /// </summary>
        public async Task<ConditionRecord> EncodeImagesAsync(QwenImageFeatures features, Tensor<float> dino, int[] dinoViews, bool sync = false) {
            if (features == null) {
                throw new ArgumentNullException(nameof(features));
            }
            var prompt = ImagePrompt(features.Grids);
            int[] all = Enumerable.Range(0, prompt.Ids.Length).ToArray();
            var hidden = await RunAsync(prompt, features.Features, all, sync);
            bool[] keep = Array.ConvertAll(prompt.Ids, Conditions);
            return ConditionRecord.ForImages(hidden, keep, prompt.Cells, features.Grids.Length > 1 ? prompt.Views : null, dino, dinoViews);
        }

        /// <summary>The last hidden states of the tokens <paramref name="kept"/> of <paramref name="prompt"/>, (1, kept,
        /// hidden size). The caller owns them.</summary>
        internal async Task<Tensor<float>> RunAsync(Prompt prompt, Tensor<float> features, int[] kept, bool sync) {
            int t = prompt.Ids.Length;
            using var inputIds = new Tensor<int>(new TensorShape(1, t), prompt.Ids);
            using var keptIndices = new Tensor<int>(new TensorShape(kept.Length), kept);
            using var positions = new Tensor<float>(new TensorShape(t, 3), prompt.Positions);
            using var textWeight = new Tensor<float>(new TensorShape(1, t, 1), Array.ConvertAll(prompt.FeatureRows, r => r > 0 ? 0f : 1f));
            using var featureRows = new Tensor<int>(new TensorShape(t), prompt.FeatureRows);
            SetInput("input_ids", inputIds);
            SetInput("kept", keptIndices);
            SetInput("positions", positions);
            SetInput("text_weight", textWeight);
            SetInput("features", features);
            SetInput("feature_rows", featureRows);
            await RunAsync(sync);
            return (Tensor<float>)Worker.TakeOutput(0);
        }

        /// <summary>The tokens of a prompt, and the place of each in its image.</summary>
        internal sealed class Prompt {

            public int[] Ids { get; }

            /// <summary>
            /// The (temporal, height, width) position of each token, (T · 3), as transformers' <c>get_rope_index</c>.
            /// Text tokens count up on all three axes. The tokens of an image share the temporal position of its start and
            /// add their row and column to it, and the text goes on after the longer side.
            /// </summary>
            public float[] Positions { get; }

            /// <summary>The row of each token in <see cref="QwenImageFeatures.Features"/>, 0 for text.</summary>
            public int[] FeatureRows { get; }

            /// <summary>The normalized (row, column) of the center of each image token in its image, -1 for text,
            /// (T · 2): blip3d's <c>image_token_rc</c>.</summary>
            public float[] Cells { get; }

            /// <summary>The image of each image token, -1 for text: blip3d's <c>image_token_views</c>.</summary>
            public int[] Views { get; }

            /// <param name="ids">The token ids, with as many image tokens as the grids have cells.</param>
            public Prompt(int[] ids, int imageToken, int2[] grids) {
                Ids = ids;
                Positions = new float[3 * ids.Length];
                FeatureRows = new int[ids.Length];
                Cells = new float[2 * ids.Length];
                Views = new int[ids.Length];
                Array.Fill(Cells, -1f);
                Array.Fill(Views, -1);
                int next = 0, row = 1, image = 0;
                for (int i = 0; i < ids.Length;) {
                    if (ids[i] != imageToken || image == grids.Length) {
                        Positions[3 * i] = Positions[3 * i + 1] = Positions[3 * i + 2] = next++;
                        i++;
                        continue;
                    }
                    int2 grid = grids[image];
                    for (int k = 0; k < grid.x * grid.y; k++, i++) {
                        int y = k / grid.y, x = k % grid.y;
                        Positions[3 * i] = next;
                        Positions[3 * i + 1] = next + y;
                        Positions[3 * i + 2] = next + x;
                        FeatureRows[i] = row++;
                        Cells[2 * i] = (y + 0.5f) / grid.x;
                        Cells[2 * i + 1] = (x + 0.5f) / grid.y;
                        Views[i] = image;
                    }
                    next += math.cmax(grid);
                    image++;
                }
            }
        }
    }
}
