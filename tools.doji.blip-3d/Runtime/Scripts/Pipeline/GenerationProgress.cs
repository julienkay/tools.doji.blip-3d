using System;

namespace Doji.AI.Blip3D {

    /// <summary>The stages of a generation, in their order.</summary>
    public enum GenerationStage {
        /// <summary>Finds the models, and downloads them the first time.</summary>
        Models,
        /// <summary>Reads the prompt or the pictures.</summary>
        Input,
        /// <summary>Makes the coarse form of the object.</summary>
        Structure,
        /// <summary>Makes the detailed shape.</summary>
        Shape,
        /// <summary>Makes the colors and the material.</summary>
        Texture,
        /// <summary>Makes the mesh and its textures.</summary>
        Mesh,
    }

    /// <summary>How far a generation is.</summary>
    public readonly struct GenerationProgress {

        public GenerationStage Stage { get; }

        /// <summary>The finished part of the stage, from 0 to 1.</summary>
        public float StageFraction { get; }

        /// <summary>The finished part of the generation, from 0 to 1, by estimated time. The download of the models does
        /// not count.</summary>
        public float Fraction { get; }

        public GenerationProgress(GenerationStage stage, float stageFraction, float fraction) {
            Stage = stage;
            StageFraction = stageFraction;
            Fraction = fraction;
        }
    }

    /// <summary>The parts of the stages that take a noticeable time, in their order.</summary>
    internal enum GenerationWork {
        Models, Encode, StructureFlow, ShapeFlow, Upsample, FineShapeFlow, ShapeDecoder, TextureFlow, TextureDecoder, Mesh,
    }

    /// <summary>Turns the progress of each part of the work into that of its stage and of the generation.</summary>
    internal sealed class ProgressPlan {

        // Seconds of each part on an RTX 3060. Only their ratios matter.
        private static readonly (GenerationStage Stage, float Standard, float High)[] s_work = {
            (GenerationStage.Models, 0, 0),
            (GenerationStage.Input, 12, 15),
            (GenerationStage.Structure, 35, 35),
            (GenerationStage.Shape, 85, 85),
            (GenerationStage.Shape, 0, 14),
            (GenerationStage.Shape, 0, 700),
            (GenerationStage.Shape, 15, 70),
            (GenerationStage.Texture, 73, 580),
            (GenerationStage.Texture, 12, 61),
            // Only the bake: the other mesh steps run during the texture flow.
            (GenerationStage.Mesh, 7, 25),
        };

        private readonly bool _high;
        private readonly IProgress<GenerationProgress> _progress;
        private GenerationWork _work;

        public ProgressPlan(bool high, IProgress<GenerationProgress> progress) {
            _high = high;
            _progress = progress;
        }

        public void Begin(GenerationWork work) {
            _work = work;
            Report(0);
        }

        /// <param name="fraction">The finished part of the current work, from 0 to 1.</param>
        public void Report(float fraction) {
            var stage = s_work[(int)_work].Stage;
            float total = 0, done = 0, stageTotal = 0, stageDone = 0;
            for (int i = 0; i < s_work.Length; i++) {
                float seconds = _high ? s_work[i].High : s_work[i].Standard;
                float finished = i < (int)_work ? seconds : i == (int)_work ? seconds * fraction : 0;
                total += seconds;
                done += finished;
                if (s_work[i].Stage == stage) {
                    stageTotal += seconds;
                    stageDone += finished;
                }
            }
            // The models stage has no estimate: its own fraction is that of the download.
            _progress?.Report(new GenerationProgress(stage, stageTotal > 0 ? stageDone / stageTotal : fraction, done / total));
        }
    }
}
