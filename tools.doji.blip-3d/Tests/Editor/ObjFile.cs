using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>Writes a mesh as a Wavefront OBJ file, to look at a result outside Unity or import it.</summary>
    internal static class ObjFile {

        /// <summary>
        /// OBJ is right-handed: x is negated and the triangles reversed, as Unity's importer undoes, so the file
        /// imports back as the same mesh.
        /// </summary>
        public static void Write(string path, Mesh mesh) {
            var text = new StringBuilder();
            var c = CultureInfo.InvariantCulture;
            foreach (var v in mesh.vertices) {
                text.Append("v ").Append((-v.x).ToString("g6", c)).Append(' ').Append(v.y.ToString("g6", c)).Append(' ')
                    .Append(v.z.ToString("g6", c)).Append('\n');
            }
            foreach (var n in mesh.normals) {
                text.Append("vn ").Append((-n.x).ToString("g6", c)).Append(' ').Append(n.y.ToString("g6", c)).Append(' ')
                    .Append(n.z.ToString("g6", c)).Append('\n');
            }
            int[] t = mesh.triangles;
            for (int i = 0; i < t.Length; i += 3) {
                int a = t[i] + 1, b = t[i + 2] + 1, d = t[i + 1] + 1;
                text.Append($"f {a}//{a} {b}//{b} {d}//{d}\n");
            }
            File.WriteAllText(path, text.ToString());
        }
    }
}
