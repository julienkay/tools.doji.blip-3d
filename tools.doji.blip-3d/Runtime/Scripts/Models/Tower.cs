using System;
using System.Threading;
using System.Threading.Tasks;
using Doji.AI.ModelHub;
using Doji.Downloads;
using Doji.Gguf;
using Unity.InferenceEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// One stage of the BLIP-3D cascade from its GGUF file: the flow, and the connector that turns a
    /// <see cref="ConditionRecord"/> into the flow's conditioning. blip3d's <c>Tower</c>.
    /// </summary>
    /// <remarks>
    /// Nothing is on the GPU until the first run. <see cref="Unload"/> frees the GPU memory between generations, so
    /// that the stages of the cascade take VRAM one at a time.
    /// </remarks>
    public sealed class Tower : IDisposable {

        /// <summary>Whether the flows opened from now on compute attention scores from int8 queries and keys. For tests
        /// that compare with float32 scores.</summary>
        internal static bool IntegerAttention { get; set; } = true;

        /// <summary>The largest number of voxels whose conditional and unconditional passes run as one batch. Above it they
        /// run one after the other, which takes the same time and half the memory.</summary>
        internal static int MaxPairVoxels { get; set; } = 8192;

        public TowerConfig Config { get; }
        public Conditioning Conditioning { get; }

        /// <summary>The flow of the sparse structure tower; null for the other towers.</summary>
        public SparseStructureFlow SparseStructureFlow { get; }

        /// <summary>The flow of the shape and texture towers; null for the sparse structure tower.</summary>
        public StructuredLatentFlow StructuredLatentFlow { get; }

        private readonly FlowEulerSampler _sampler;

        private Tower(GgufFile file, BackendType backend) {
            Config = TowerGguf.Config(file);
            Conditioning = new Conditioning(file, backend);
            if (Config.Kind == TowerKind.SparseStructure) {
                SparseStructureFlow = new SparseStructureFlow(file, Config, backend);
            } else {
                StructuredLatentFlow = new StructuredLatentFlow(file, Config, backend);
            }
            _sampler = new FlowEulerSampler(backend);
        }

        /// <summary>Opens the tower in the GGUF file at <paramref name="path"/>.</summary>
        public static Tower FromGguf(string path, BackendType backend = BackendType.GPUCompute) {
            return new Tower(GgufFile.Open(path), backend);
        }

        /// <summary>
        /// Opens a tower from a GGUF file of a Hugging Face repository that AI Model Hub has already downloaded.
        /// </summary>
        /// <param name="modelId">The repository, declared in a model-hub-manifest.json.</param>
        /// <param name="ggufFile">The GGUF file in the repository.</param>
        public static Tower FromSingleFile(string modelId, string ggufFile, BackendType backend = BackendType.GPUCompute) {
            return FromGguf(Hub.GetFilePath(modelId, ggufFile), backend);
        }

        /// <summary>
        /// Opens a tower from a GGUF file of a Hugging Face repository through AI Model Hub, which downloads it the
        /// first time and when the project's manifest pins a newer revision.
        /// </summary>
        /// <param name="modelId">The repository, declared in a model-hub-manifest.json.</param>
        /// <param name="ggufFile">The GGUF file in the repository.</param>
        public static async Task<Tower> FromSingleFileAsync(string modelId, string ggufFile, BackendType backend = BackendType.GPUCompute,
            IProgress<DownloadProgress> progress = null, CancellationToken cancellationToken = default) {
            string path = await Hub.GetFilePathAsync(modelId, ggufFile, progress, cancellationToken);
            return FromGguf(path, backend);
        }

        /// <summary>
        /// Samples the sparse structure latent (1, 8, 16, 16, 16) from <paramref name="noise"/>, as blip3d's
        /// <c>sample_ss_released</c> does: Euler steps with CFG inside the interval and the rescale with torch's
        /// unbiased std. The unconditional pass runs in the same batch as the conditional one.
        /// </summary>
        /// <param name="noise">The starting latent. Not changed.</param>
        /// <param name="callback">Called after each step with the step index and the latent, which the sampler owns.</param>
        /// <returns>The latent at t = 0. The caller owns it.</returns>
        public Task<Tensor<float>> SampleSparseStructureAsync(ConditionRecord record, Tensor<float> noise, StageParams p,
            Action<int, Tensor<float>> callback = null, bool sync = false) {
            if (SparseStructureFlow == null) {
                throw new InvalidOperationException($"The {Config.Kind} tower has no sparse structure flow.");
            }
            return SampleAsync(record, noise, p, RescaleStd.Unbiased,
                (x, t, cond) => SparseStructureFlow.ExecuteAsync(x, t, cond, sync), callback, sync);
        }

        /// <summary>
        /// Samples the shape latent of the voxels of <paramref name="voxels"/> from <paramref name="noise"/>, as
        /// blip3d's <c>sample_shape</c> does: Euler steps with CFG inside the interval and the rescale with one
        /// population std over all voxels and channels. The unconditional pass runs in the same batch as the
        /// conditional one.
        /// </summary>
        /// <param name="voxels">The occupied cells of the sparse structure stage, in the order of the rows of
        /// <paramref name="noise"/>.</param>
        /// <param name="noise">The starting features, (1, voxels, channels). Not changed.</param>
        /// <param name="callback">Called after each step with the step index and the latent, which the sampler owns.</param>
        /// <returns>The normalized shape latent at t = 0, (1, voxels, channels). The caller owns it.</returns>
        public async Task<Tensor<float>> SampleShapeAsync(ConditionRecord record, VoxelGrid voxels, Tensor<float> noise, StageParams p,
            Action<int, Tensor<float>> callback = null, bool sync = false) {
            if (Config.Kind != TowerKind.Shape) {
                throw new InvalidOperationException($"The {Config.Kind} tower is not the shape tower.");
            }
            if (noise.shape.rank != 3 || noise.shape[1] != voxels.Count) {
                throw new ArgumentException($"The noise must be (1, {voxels.Count}, channels), not {noise.shape}.", nameof(noise));
            }
            using var coords = Coords(voxels);
            return await SampleAsync(record, noise, p, RescaleStd.Population,
                (x, t, cond) => StructuredLatentFlow.ExecuteAsync(x, coords, t, cond, sync: sync), callback, sync);
        }

        /// <summary>
        /// Samples the texture latent of the voxels of <paramref name="voxels"/> on their shape, as blip3d's
        /// <c>sample_tex</c> does: the flow reads the noisy texture latent and the shape latent, with the guidance of
        /// the shape stage.
        /// </summary>
        /// <param name="voxels">The occupied cells, in the order of the rows of <paramref name="shape"/>.</param>
        /// <param name="shape">The normalized shape latent of <see cref="SampleShapeAsync"/>, (1, voxels, shape
        /// channels). blip3d normalizes the raw shape latent again with the texture flow's statistics of it, which are
        /// those of the shape flow, so it is the shape flow's output as it is. Not changed.</param>
        /// <param name="noise">The starting texture latent, (1, voxels, channels). Not changed.</param>
        /// <param name="callback">Called after each step with the step index and the latent, which the sampler owns.</param>
        /// <returns>The normalized texture latent at t = 0, (1, voxels, channels). The caller owns it.</returns>
        public async Task<Tensor<float>> SampleTextureAsync(ConditionRecord record, VoxelGrid voxels, Tensor<float> shape,
            Tensor<float> noise, StageParams p, Action<int, Tensor<float>> callback = null, bool sync = false) {
            if (Config.Kind != TowerKind.Texture) {
                throw new InvalidOperationException($"The {Config.Kind} tower is not the texture tower.");
            }
            if (noise.shape.rank != 3 || noise.shape[1] != voxels.Count || noise.shape[2] != Config.OutChannels) {
                throw new ArgumentException($"The noise must be (1, {voxels.Count}, {Config.OutChannels}), not {noise.shape}.", nameof(noise));
            }
            int shapeChannels = Config.InChannels - Config.OutChannels;
            if (shape.shape.rank != 3 || shape.shape[1] != voxels.Count || shape.shape[2] != shapeChannels) {
                throw new ArgumentException($"The shape latent must be (1, {voxels.Count}, {shapeChannels}), not {shape.shape}.", nameof(shape));
            }
            using var coords = Coords(voxels);
            return await SampleAsync(record, noise, p, RescaleStd.Population,
                (x, t, cond) => StructuredLatentFlow.ExecuteAsync(x, coords, t, cond, shape, sync), callback, sync);
        }

        /// <summary>The (i, j, k) of each cell as float, (N, 3).</summary>
        private static Tensor<float> Coords(VoxelGrid voxels) {
            var values = new float[3 * voxels.Count];
            for (int n = 0; n < voxels.Count; n++) {
                var c = voxels.Cells[n];
                values[3 * n] = c.x;
                values[3 * n + 1] = c.y;
                values[3 * n + 2] = c.z;
            }
            return new Tensor<float>(new TensorShape(voxels.Count, 3), values);
        }

        /// <summary>The Euler loop of every stage, with the velocity of <paramref name="velocity"/>.</summary>
        private async Task<Tensor<float>> SampleAsync(ConditionRecord record, Tensor<float> noise, StageParams p, RescaleStd std,
            Func<Tensor<float>, Tensor<float>, Tensor<float>, Task<Tensor<float>>> velocity,
            Action<int, Tensor<float>> callback, bool sync) {
            var (pair, conditional) = await Conditioning.ExecuteAsync(record, sync);
            var x = noise;
            Tensor<float> unconditional = null;
            try {
                if (noise.shape.rank == 3 && noise.shape[1] > MaxPairVoxels) {
                    float[] both = await DownloadAsync(pair, sync);
                    unconditional = new Tensor<float>(conditional.shape, both.AsSpan(both.Length / 2).ToArray());
                    pair.Dispose();
                }
                double[] times = p.Times();
                using var timestep = new Tensor<float>(new TensorShape(1));
                for (int i = 0; i < p.Steps; i++) {
                    double t = times[i], tPrev = times[i + 1];
                    bool guided = p.Guided(t);
                    timestep.Upload(new[] { (float)(1000 * t) });
                    Tensor<float> next;
                    if (guided && unconditional != null) {
                        using var v = await PairAsync(await DownloadAsync(await velocity(x, timestep, conditional), sync),
                            await velocity(x, timestep, unconditional), sync);
                        next = _sampler.Step(x, v, t, tPrev, p, std);
                    } else {
                        next = _sampler.Step(x, await velocity(x, timestep, guided ? pair : conditional), t, tPrev, p, std);
                    }
                    if (x != noise) {
                        x.Dispose();
                    }
                    x = next;
                    callback?.Invoke(i, x);
                }
                return x;
            } catch {
                if (x != noise) {
                    x.Dispose();
                }
                throw;
            } finally {
                pair.Dispose();
                conditional.Dispose();
                unconditional?.Dispose();
            }
        }

        private static async Task<float[]> DownloadAsync(Tensor<float> tensor, bool sync) {
            using var readback = sync ? tensor.ReadbackAndClone() : await tensor.ReadbackAndCloneAsync();
            return readback.DownloadToArray();
        }

        /// <summary>The conditional and the unconditional velocity as the batch of two that one pass gives.</summary>
        private static async Task<Tensor<float>> PairAsync(float[] conditional, Tensor<float> unconditional, bool sync) {
            var values = new float[2 * conditional.Length];
            conditional.CopyTo(values, 0);
            (await DownloadAsync(unconditional, sync)).CopyTo(values, conditional.Length);
            var shape = unconditional.shape;
            shape[0] = 2;
            return new Tensor<float>(shape, values);
        }

        /// <summary>Frees the GPU memory of the tower. The next run uploads the weights again.</summary>
        public void Unload() {
            Conditioning.Unload();
            SparseStructureFlow?.Unload();
            StructuredLatentFlow?.Unload();
        }

        public void Dispose() {
            Conditioning.Dispose();
            SparseStructureFlow?.Dispose();
            StructuredLatentFlow?.Dispose();
            _sampler.Dispose();
        }
    }
}
