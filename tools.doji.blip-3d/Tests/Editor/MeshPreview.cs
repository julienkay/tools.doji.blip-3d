using System.IO;
using System.Linq;
using UnityEngine;

namespace Doji.AI.Blip3D.Tests {

    /// <summary>Renders a mesh to a PNG file, to look at a result of a headless test run.</summary>
    internal static class MeshPreview {

        /// <summary>
        /// Renders <paramref name="mesh"/> (in a unit cube around the origin) from the front, 30 degrees above, with
        /// each triangle shaded by its normal against a light from the upper left, to <paramref name="path"/>. Back
        /// faces are culled, so a triangle wound the wrong way is missing. <paramref name="texture"/> colors a mesh with
        /// UV coordinates.
        /// </summary>
        public static void Render(Mesh source, string path, int size = 768, Texture texture = null) {
            // A copy with the shading in the vertex colors, which MeshPreview.shader draws without any lights, with
            // depth and back faces culled. A mesh with vertex colors (the base color of the texture decoder) keeps them
            // under the shading.
            var mesh = Object.Instantiate(source);
            var normals = mesh.normals;
            var albedo = source.colors;
            bool colored = albedo.Length == normals.Length;
            var colors = new Color[normals.Length];
            var light = new Vector3(-0.4f, 0.8f, -0.45f).normalized;
            for (int i = 0; i < normals.Length; i++) {
                float shade = 0.3f + 0.7f * Mathf.Max(0f, Vector3.Dot(normals[i], light));
                var a = texture != null ? Color.white : colored ? albedo[i] : new Color(0.85f, 0.8f, 0.7f);
                colors[i] = new Color(a.r * shade, a.g * shade, a.b * shade, 1f);
            }
            mesh.colors = colors;

            var material = new Material(Shader.Find("Hidden/Doji/Blip3D/MeshPreview")) { mainTexture = texture };
            var target = new RenderTexture(size, size, 24) { antiAliasing = 4 };
            var cameraObject = new GameObject("Preview camera") { hideFlags = HideFlags.HideAndDontSave };
            var meshObject = new GameObject("Preview mesh") { hideFlags = HideFlags.HideAndDontSave };
            try {
                meshObject.AddComponent<MeshFilter>().sharedMesh = mesh;
                meshObject.AddComponent<MeshRenderer>().sharedMaterials = Enumerable.Repeat(material, mesh.subMeshCount).ToArray();
                var camera = cameraObject.AddComponent<Camera>();
                camera.transform.position = Quaternion.Euler(30f, -35f, 0f) * new Vector3(0f, 0f, -2.2f);
                camera.transform.LookAt(Vector3.zero);
                camera.fieldOfView = 35f;
                camera.clearFlags = CameraClearFlags.SolidColor;
                camera.backgroundColor = new Color(0.12f, 0.13f, 0.15f, 1f);
                camera.targetTexture = target;
                camera.Render();

                var previous = RenderTexture.active;
                RenderTexture.active = target;
                var image = new Texture2D(size, size, TextureFormat.RGB24, false);
                image.ReadPixels(new Rect(0, 0, size, size), 0, 0);
                image.Apply();
                RenderTexture.active = previous;
                File.WriteAllBytes(path, image.EncodeToPNG());
                Object.DestroyImmediate(image);
            } finally {
                Object.DestroyImmediate(cameraObject);
                Object.DestroyImmediate(meshObject);
                target.Release();
                Object.DestroyImmediate(target);
                Object.DestroyImmediate(material);
                Object.DestroyImmediate(mesh);
            }
        }
    }
}
