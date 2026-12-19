using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;

namespace Doji.AI.Blip3D.Editor {

    /// <summary>Pictures for a generation: files on disk, inside or outside the project.</summary>
    internal static class InputImage {

        public const string Extensions = "png,jpg,jpeg";

        // Files that Unity can decode at runtime. Other formats go through their imported texture.
        private static bool IsDecodable(string path) =>
            Extensions.Split(',').Contains(Path.GetExtension(path).TrimStart('.').ToLowerInvariant());

        /// <summary>The picture at <paramref name="path"/>, or null if it cannot be read. The caller destroys it.</summary>
        /// <remarks>It comes from the file and not from the imported texture, whose size and compression follow the import
        /// settings.</remarks>
        public static Texture2D Load(string path) {
            if (!File.Exists(path)) {
                return null;
            }
            if (IsDecodable(path)) {
                var texture = new Texture2D(2, 2) { hideFlags = HideFlags.HideAndDontSave };
                if (texture.LoadImage(File.ReadAllBytes(path))) {
                    return texture;
                }
                UnityEngine.Object.DestroyImmediate(texture);
                return null;
            }
            var asset = AssetDatabase.LoadAssetAtPath<Texture2D>(path);
            if (asset == null) {
                return null;
            }
            var pixels = ConditionImage.FromTexture(asset);
            var copy = new Texture2D(pixels.Width, pixels.Height, pixels.HasAlpha ? TextureFormat.RGBA32 : TextureFormat.RGB24, false) {
                hideFlags = HideFlags.HideAndDontSave
            };
            copy.SetPixels32(pixels.ToPixels());
            copy.Apply();
            return copy;
        }

        /// <summary>The pictures of the current drag, from the Project window or from a file browser.</summary>
        public static IEnumerable<string> Dragged() {
            if (DragAndDrop.objectReferences.Length > 0) {
                return DragAndDrop.objectReferences.Where(o => o is Texture2D or Sprite).Select(AssetDatabase.GetAssetPath)
                    .Where(p => !string.IsNullOrEmpty(p)).Distinct();
            }
            return (DragAndDrop.paths ?? Array.Empty<string>()).Where(IsDecodable).Select(ToProjectPath);
        }

        /// <summary>The path relative to the project if the file is in its Assets folder, or else the path as it is.</summary>
        public static string ToProjectPath(string path) {
            string relative = FileUtil.GetProjectRelativePath(path.Replace('\\', '/'));
            return string.IsNullOrEmpty(relative) ? path : relative;
        }
    }
}
