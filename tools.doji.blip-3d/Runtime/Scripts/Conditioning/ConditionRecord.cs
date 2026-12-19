using System;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>The kind of input a record comes from.</summary>
    public enum Modality {
        /// <summary>A text prompt (blip3d's <c>t</c>).</summary>
        Text,
        /// <summary>One image (<c>i1</c>).</summary>
        Image,
        /// <summary>Two to four unposed views of one object (<c>im</c>).</summary>
        MultiView,
    }

    /// <summary>
    /// The encoder features of one input: the last hidden states of Qwen3-VL and, for images, the DINOv3 tokens.
    /// The same record conditions all towers; each tower's connector turns it into its own tokens.
    /// This is blip3d's encoder record (<c>CondEncoder.encode</c>).
    /// </summary>
    /// <remarks>
    /// The record does not own the tensors. Per-token metadata stays on the CPU: it decides which tokens a tower
    /// attends to, and the GPU never has to read it back.
    /// </remarks>
    public sealed class ConditionRecord {

        public Modality Modality { get; }

        /// <summary>The Qwen hidden states, (1, T, hidden size).</summary>
        public Tensor<float> Qwen { get; }

        /// <summary>Whether each Qwen token conditions the flows (structural tokens do not), (T).</summary>
        public bool[] QwenKeep { get; }

        /// <summary>
        /// The normalised cell centre (row, col) of each Qwen image token within its view, -1 for other tokens,
        /// (T × 2). Null for text.
        /// </summary>
        public float[] QwenRc { get; }

        /// <summary>The view of each Qwen image token, -1 for other tokens, (T). Only for <see cref="Modality.MultiView"/>.</summary>
        public int[] QwenViews { get; }

        /// <summary>The DINOv3 tokens of all views, (1, K, 1024). Null for text.</summary>
        public Tensor<float> Dino { get; }

        /// <summary>The view of each DINO token, (K). Null for text.</summary>
        public int[] DinoViews { get; }

        public int QwenTokens => QwenKeep.Length;
        public int DinoTokens => DinoViews?.Length ?? 0;

        private ConditionRecord(Modality modality, Tensor<float> qwen, bool[] qwenKeep, float[] qwenRc, int[] qwenViews,
            Tensor<float> dino, int[] dinoViews) {
            Modality = modality;
            Qwen = qwen ?? throw new ArgumentNullException(nameof(qwen));
            QwenKeep = qwenKeep ?? throw new ArgumentNullException(nameof(qwenKeep));
            if (qwen.shape.rank != 3 || qwen.shape[0] != 1 || qwen.shape[1] != qwenKeep.Length) {
                throw new ArgumentException($"The Qwen hidden states must be (1, {qwenKeep.Length}, hidden size), not {qwen.shape}.", nameof(qwen));
            }
            QwenRc = qwenRc;
            QwenViews = qwenViews;
            Dino = dino;
            DinoViews = dinoViews;
        }

        /// <summary>This image record with other DINO tokens. It shares the Qwen hidden states.</summary>
        public ConditionRecord WithDino(Tensor<float> dino, int[] dinoViews) {
            if (Modality == Modality.Text) {
                throw new InvalidOperationException("A text record has no DINO tokens.");
            }
            return ForImages(Qwen, QwenKeep, QwenRc, QwenViews, dino, dinoViews);
        }

        /// <summary>A text record. Text records keep only the tokens that condition the flows.</summary>
        public static ConditionRecord ForText(Tensor<float> qwen) {
            var keep = new bool[qwen.shape[1]];
            Array.Fill(keep, true);
            return new ConditionRecord(Modality.Text, qwen, keep, null, null, null, null);
        }

        /// <summary>
        /// A record of one image (<paramref name="qwenViews"/> null) or of several views.
        /// </summary>
        public static ConditionRecord ForImages(Tensor<float> qwen, bool[] qwenKeep, float[] qwenRc, int[] qwenViews,
            Tensor<float> dino, int[] dinoViews) {
            if (qwenRc == null || qwenRc.Length != 2 * qwenKeep.Length) {
                throw new ArgumentException("An image record needs the (row, col) of each Qwen token.", nameof(qwenRc));
            }
            if (qwenViews != null && qwenViews.Length != qwenKeep.Length) {
                throw new ArgumentException("An image record needs the view of each Qwen token.", nameof(qwenViews));
            }
            if (dino == null || dinoViews == null || dino.shape.rank != 3 || dino.shape[1] != dinoViews.Length) {
                throw new ArgumentException("An image record needs its DINO tokens, (1, K, channels), and their views.", nameof(dino));
            }
            return new ConditionRecord(qwenViews == null ? Modality.Image : Modality.MultiView, qwen, qwenKeep, qwenRc, qwenViews, dino, dinoViews);
        }
    }
}
