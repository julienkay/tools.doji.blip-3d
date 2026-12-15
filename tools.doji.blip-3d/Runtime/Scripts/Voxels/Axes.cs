using UnityEngine;

namespace Doji.AI.Blip3D {

    /// <summary>
    /// TRELLIS's axes in Unity: TRELLIS works right-handed with z up, Unity left-handed with y up.
    /// </summary>
    /// <remarks>
    /// (x, y, z) of TRELLIS is (-x, z, -y) in Unity. glTF export (glTFast) negates Unity's x, which gives
    /// (x, z, -y): the axes of TRELLIS.2's <c>to_glb</c>. The map is a mirror: it turns cross(b - a, c - a) of a
    /// triangle to the other side, so a mesh in Unity takes the corners of each triangle in reverse to keep its
    /// outward side.
    /// </remarks>
    internal static class Axes {

        public static Vector3 FromTrellis(Vector3 v) => new Vector3(-v.x, v.z, -v.y);

        public static Vector3 FromTrellis(float x, float y, float z) => new Vector3(-x, z, -y);
    }
}
