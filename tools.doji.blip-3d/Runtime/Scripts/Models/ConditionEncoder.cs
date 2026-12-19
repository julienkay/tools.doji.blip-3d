using System;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// Turns a caption or one to four pictures of an object into the <see cref="ConditionRecord"/> that conditions all
    /// towers. This is blip3d's <c>CondEncoder</c>.
    /// </summary>
    /// <remarks>
    /// The encoders run one after the other, and each leaves the GPU before the next one starts, unless
    /// <see cref="KeepLoaded"/> is set.
    /// </remarks>
    public sealed class ConditionEncoder : IDisposable {

        /// <summary>The most views of one object that BLIP-3D takes.</summary>
        public const int MaxViews = 4;

        private readonly QwenEncoder _qwen;
        private readonly QwenVisionEncoder _vision;
        private readonly DinoEncoder _dino;

        /// <param name="qwen">The language model.</param>
        /// <param name="vision">Its vision tower, only for images.</param>
        /// <param name="dino">DINOv3, only for images.</param>
        /// <remarks>The encoder disposes all three.</remarks>
        public ConditionEncoder(QwenEncoder qwen, QwenVisionEncoder vision = null, DinoEncoder dino = null) {
            _qwen = qwen ?? throw new ArgumentNullException(nameof(qwen));
            _vision = vision;
            _dino = dino;
        }

        /// <summary>
        /// Keeps the weights of the encoders on the GPU after a run. The next run starts faster, and the encoders take
        /// VRAM while the flows run.
        /// </summary>
        public bool KeepLoaded { get; set; }

        /// <summary>The record of a caption. The caller disposes <see cref="ConditionRecord.Qwen"/>.</summary>
        public async Task<ConditionRecord> EncodeTextAsync(string caption, bool sync = false) {
            var record = await _qwen.EncodeTextAsync(caption, sync: sync);
            Release(_qwen);
            return record;
        }

        /// <summary>The record of one picture. The caller disposes <see cref="ConditionRecord.Qwen"/> and
        /// <see cref="ConditionRecord.Dino"/>.</summary>
        public Task<ConditionRecord> EncodeImageAsync(ConditionImage image, bool sync = false) => EncodeImagesAsync(new[] { image }, sync);

        /// <summary>
        /// The two records of one picture for the 1024³ cascade: the second one, for the towers on the 64³ grid, has the
        /// DINOv3 tokens of the picture at 1024 x 1024 pixels instead of 512 x 512. The caller disposes the
        /// <see cref="ConditionRecord.Dino"/> of both and the <see cref="ConditionRecord.Qwen"/> that they share.
        /// </summary>
        /// <remarks>For a caption or several views blip3d uses one record for all towers.</remarks>
        public async Task<(ConditionRecord record, ConditionRecord fine)> EncodeImageForCascadeAsync(ConditionImage image, bool sync = false) {
            ThrowWithoutImageEncoders();
            var (dino, views) = await _dino.EncodeAsync(new[] { image }, 1024, sync);
            try {
                var record = await EncodeImageAsync(image, sync);
                return (record, record.WithDino(dino, views));
            } catch {
                dino.Dispose();
                throw;
            }
        }

        private void ThrowWithoutImageEncoders() {
            if (_vision == null || _dino == null) {
                throw new InvalidOperationException("Images need the vision tower of Qwen3-VL and DINOv3. Pass both to the constructor.");
            }
        }

        /// <summary>
        /// The record of one to <see cref="MaxViews"/> pictures of the same object, from any directions and in any order.
        /// The caller disposes <see cref="ConditionRecord.Qwen"/> and <see cref="ConditionRecord.Dino"/>.
        /// </summary>
        public async Task<ConditionRecord> EncodeImagesAsync(IReadOnlyList<ConditionImage> images, bool sync = false) {
            ThrowWithoutImageEncoders();
            if (images == null || images.Count < 1 || images.Count > MaxViews) {
                throw new ArgumentException($"BLIP-3D takes 1 to {MaxViews} images, not {images?.Count ?? 0}.", nameof(images));
            }
            var (dino, dinoViews) = await _dino.EncodeAsync(images, sync: sync);
            try {
                Release(_dino);
                using var features = await _vision.EncodeAsync(images, sync);
                Release(_vision);
                var record = await _qwen.EncodeImagesAsync(features, dino, dinoViews, sync);
                Release(_qwen);
                return record;
            } catch {
                dino.Dispose();
                throw;
            }
        }

        private void Release(ModelRunner encoder) {
            if (!KeepLoaded) {
                encoder.Unload();
            }
        }

        /// <summary>Frees the GPU memory of the encoders. The next run uploads the weights again.</summary>
        public void Unload() {
            _qwen.Unload();
            _vision?.Unload();
            _dino?.Unload();
        }

        public void Dispose() {
            _qwen.Dispose();
            _vision?.Dispose();
            _dino?.Dispose();
        }
    }
}
