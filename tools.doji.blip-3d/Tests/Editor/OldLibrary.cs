using System.Collections.Generic;
using Doji.AI.Blip3D.Editor;
using UnityEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>Holds inputs as the library of the window does, for <see cref="WindowTest"/>.</summary>
    internal sealed class OldLibrary : ScriptableObject {
        public List<GenerationInput> Inputs = new();
    }
}
