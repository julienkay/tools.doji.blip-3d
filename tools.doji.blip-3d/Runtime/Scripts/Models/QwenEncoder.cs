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
using F = Unity.InferenceEngine.Functional;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// The Qwen3-VL-2B-Instruct encoder of the conditioning, for text: the last hidden states of its language model,
    /// after the final norm, for a caption in BLIP-3D's prompt. This is the text half of blip3d's
    /// <c>CondEncoder.encode</c>.
    /// </summary>
    /// <remarks>
    /// The model is the language model in a GGUF file of llama.cpp (architecture <c>qwen3vl</c>), for example
    /// <see cref="DefaultFile"/> of <see cref="DefaultModelId"/>. Its LM head never runs. For text without images,
    /// the three axes of the multimodal rotary embedding of Qwen3-VL all have the position of the token, so the layers
    /// are those of Qwen3 (<see cref="LlamaGguf.HiddenStates"/>).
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
        public PreTrainedTokenizerBase Tokenizer { get; }

        private readonly HashSet<int> _structural = new();

        private QwenEncoder(GgufFile file, BackendType backend) : base(Build(file), backend, layersPerFrame: 100) {
            Tokenizer = GgufTokenizer.Load(file);
            foreach (string token in StructuralTokens) {
                if (Tokenizer.ConvertTokensToIds(token) is int id && id >= 0) {
                    _structural.Add(id);
                }
            }
            foreach (string role in new[] { "user", "assistant" }) {
                _structural.UnionWith(Tokenizer.Encode(role, addSpecialTokens: false).InputIds);
            }
        }

        /// <summary>
        /// The graph: the hidden states after the final norm, at the token indices of the input <c>kept</c>.
        /// </summary>
        private static ModelFile Build(GgufFile file) {
            var config = LlamaGguf.Config(file);
            var graph = new FunctionalGraph();
            var w = new GgufWeights(file, graph);
            var inputIds = graph.AddInput<int>(new DynamicTensorShape(1, -1), "input_ids");
            var kept = graph.AddInput<int>(new DynamicTensorShape(-1), "kept");
            var hidden = LlamaGguf.HiddenStates(w, config, inputIds, F.OnesLike(inputIds), config.NumHiddenLayers)[^1];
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
            int[] kept = Enumerable.Range(0, ids.Length).Where(i => !_structural.Contains(ids[i])).ToArray();
            return (ids, kept);
        }

        /// <summary>
        /// The conditioning record of <paramref name="caption"/>: the hidden states of the kept tokens, (1, K, 2048).
        /// The caller owns <see cref="ConditionRecord.Qwen"/> and disposes it.
        /// </summary>
        public async Task<ConditionRecord> EncodeTextAsync(string caption, int template = 0, bool sync = false) {
            var (ids, kept) = Tokenize(caption, template);
            using var inputIds = new Tensor<int>(new TensorShape(1, ids.Length), ids);
            using var keptIndices = new Tensor<int>(new TensorShape(kept.Length), kept);
            SetInput("input_ids", inputIds);
            SetInput("kept", keptIndices);
            await RunAsync(sync);
            return ConditionRecord.ForText((Tensor<float>)Worker.TakeOutput(0));
        }
    }
}
