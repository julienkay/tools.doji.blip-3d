namespace Doji.AI.Blip3D {

    /// <summary>The detail of a generated object.</summary>
    public enum GenerationQuality {
        /// <summary>A shape on a 512³ grid.</summary>
        Standard,
        /// <summary>A shape on a 1024³ grid. Takes many times longer, and more VRAM and RAM.</summary>
        High,
    }

    /// <summary>The number of sampling steps of the flows.</summary>
    public enum GenerationSpeed {
        /// <summary>24 steps in each flow, blip3d's current presets.</summary>
        Standard,
        /// <summary>
        /// 12 steps in each flow, so the flows take about half the time. The other sampler settings are those of
        /// <see cref="Standard"/>. For pictures, the structure and shape flows then have the released settings of
        /// TRELLIS.2. Upstream has not evaluated 12 steps for a prompt, or for the texture flow with guidance.
        /// </summary>
        Fast,
    }

    /// <summary>The options of <see cref="Blip3DPipeline"/>.</summary>
    public sealed class GenerationSettings {

        internal const int DefaultMaxTriangles = 200_000, DefaultTextureSize = 2048;

        public GenerationQuality Quality { get; set; } = GenerationQuality.Standard;

        /// <summary>The number of sampling steps of the flows. Fewer steps give a faster, coarser object.</summary>
        public GenerationSpeed Speed { get; set; } = GenerationSpeed.Standard;

        /// <summary>The start of the random numbers. Another seed gives another object for the same input.</summary>
        public int Seed { get; set; }

        /// <summary>The largest number of triangles of the mesh.</summary>
        public int MaxTriangles { get; set; } = DefaultMaxTriangles;

        /// <summary>The side of the textures in texels.</summary>
        public int TextureSize { get; set; } = DefaultTextureSize;
    }
}
