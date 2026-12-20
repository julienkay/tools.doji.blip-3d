namespace Doji.AI.Blip3D {

    /// <summary>The detail of a generated object.</summary>
    public enum GenerationQuality {
        /// <summary>A shape on a 512³ grid.</summary>
        Standard,
        /// <summary>A shape on a 1024³ grid. Takes many times longer, and more VRAM and RAM.</summary>
        High,
    }

    /// <summary>The options of <see cref="Blip3DPipeline"/>.</summary>
    public sealed class GenerationSettings {

        internal const int DefaultMaxTriangles = 200_000, DefaultTextureSize = 2048;

        public GenerationQuality Quality { get; set; } = GenerationQuality.Standard;

        /// <summary>The start of the random numbers. Another seed gives another object for the same input.</summary>
        public int Seed { get; set; }

        /// <summary>The largest number of triangles of the mesh.</summary>
        public int MaxTriangles { get; set; } = DefaultMaxTriangles;

        /// <summary>The side of the textures in texels.</summary>
        public int TextureSize { get; set; } = DefaultTextureSize;
    }
}
