using System;
using UnityEngine;
using UnityEngine.Rendering;
using Object = UnityEngine.Object;

namespace Doji.AI.Blip3D.Editor {

    /// <summary>
    /// Draws an <see cref="ObjectModel"/> to a render texture with its own lights, so that it looks the same in every render
    /// pipeline.
    /// </summary>
    internal sealed class ObjectRenderer : IDisposable {

        public const float DefaultYaw = 145f, DefaultPitch = 18f;

        private const float FieldOfView = 28f;
        private const int OpaquePass = 0, BothSidesPass = 1, TransparentPass = 2, ShadowPass = 3;

        private static readonly int s_colorMap = Shader.PropertyToID("_ColorMap");
        private static readonly int s_surfaceMap = Shader.PropertyToID("_SurfaceMap");
        private static readonly int s_uvTransform = Shader.PropertyToID("_UVTransform");
        private static readonly int s_mode = Shader.PropertyToID("_Mode");

        private readonly Material _material;
        private readonly Mesh _ground;
        private readonly MaterialPropertyBlock _properties = new();

        public ObjectRenderer() {
            _material = new Material(Shader.Find("Hidden/Doji/Blip3D/ObjectPreview")) { hideFlags = HideFlags.HideAndDontSave };
            _ground = new Mesh {
                hideFlags = HideFlags.HideAndDontSave,
                vertices = new Vector3[] { new(-1, 0, -1), new(-1, 0, 1), new(1, 0, 1), new(1, 0, -1) },
                uv = new Vector2[] { new(0, 0), new(0, 1), new(1, 1), new(1, 0) },
                triangles = new[] { 0, 1, 2, 0, 2, 3 },
            };
        }

        public static RenderTexture CreateTarget(int width, int height) => new(width, height, 24, RenderTextureFormat.ARGB32,
            QualitySettings.activeColorSpace == ColorSpace.Linear ? RenderTextureReadWrite.sRGB : RenderTextureReadWrite.Linear) {
            antiAliasing = 8, hideFlags = HideFlags.HideAndDontSave,
        };

        /// <param name="model">The object, or null for the background alone.</param>
        /// <param name="yaw">The direction of the camera around the object, in degrees.</param>
        /// <param name="pitch">The height of the camera, in degrees.</param>
        /// <param name="distance">The distance of the camera. At 1, the whole object fits.</param>
        public void Render(RenderTexture target, ObjectModel model, Color background, float yaw, float pitch, float distance) {
            using var commands = new CommandBuffer { name = "BLIP-3D preview" };
            commands.SetRenderTarget(target);
            // A clear does not convert the color to the color space of the target.
            commands.ClearRenderTarget(true, true, QualitySettings.activeColorSpace == ColorSpace.Linear ? background.linear : background);
            if (model != null) {
                Draw(commands, model, (float)target.width / target.height, yaw, pitch, distance);
            }
            Graphics.ExecuteCommandBuffer(commands);
        }

        private void Draw(CommandBuffer commands, ObjectModel model, float aspect, float yaw, float pitch, float distance) {
            var bounds = model.Bounds;
            float radius = Mathf.Max(bounds.extents.magnitude, 1e-3f);
            float half = Mathf.Deg2Rad * FieldOfView / 2;
            float narrow = Mathf.Min(half, Mathf.Atan(Mathf.Tan(half) * aspect));
            float away = distance * radius / Mathf.Sin(narrow);
            var rotation = Quaternion.Euler(pitch, yaw, 0);
            var eye = bounds.center - rotation * Vector3.forward * away;
            var view = Matrix4x4.Scale(new Vector3(1, 1, -1)) * Matrix4x4.TRS(eye, rotation, Vector3.one).inverse;
            float near = Mathf.Max(away - 2 * radius, 0.01f * radius);
            commands.SetViewProjectionMatrices(view, Matrix4x4.Perspective(FieldOfView, aspect, near, away + 3 * radius));
            _material.SetVector("_Eye", eye);
            _material.SetVector("_Right", rotation * Vector3.right);
            _material.SetVector("_Up", rotation * Vector3.up);
            _material.SetVector("_Back", rotation * Vector3.back);

            float side = 1.5f * Mathf.Max(bounds.extents.x, bounds.extents.z);
            var floor = new Vector3(bounds.center.x, bounds.min.y - 0.002f * radius, bounds.center.z);
            _properties.Clear();
            _properties.SetVector(s_uvTransform, new Vector4(1, 1, 0, 0));
            commands.DrawMesh(_ground, Matrix4x4.TRS(floor, Quaternion.identity, new Vector3(side, 1, side)), _material, 0, ShadowPass, _properties);

            foreach (bool transparent in new[] { false, true }) {
                foreach (var part in model.Parts) {
                    if (part.Transparent != transparent) {
                        continue;
                    }
                    _properties.Clear();
                    _properties.SetVector(s_uvTransform, part.UVTransform);
                    _properties.SetVector(s_mode, new Vector4(part.Color == null ? 1 : 0, part.Flat ? 1 : 0));
                    _properties.SetTexture(s_colorMap, part.Color != null ? part.Color : Texture2D.whiteTexture);
                    _properties.SetTexture(s_surfaceMap, part.Surface != null ? part.Surface : Texture2D.whiteTexture);
                    commands.DrawMesh(part.Mesh, part.Matrix, _material, part.Submesh,
                        transparent ? TransparentPass : part.Flat ? BothSidesPass : OpaquePass, _properties);
                }
            }
        }

        /// <summary>A small picture of the object from the default direction, as a PNG file.</summary>
        public byte[] RenderThumbnail(ObjectModel model, Color background, int size) {
            var target = CreateTarget(size, size);
            var image = new Texture2D(size, size, TextureFormat.RGB24, false, QualitySettings.activeColorSpace != ColorSpace.Linear);
            var active = RenderTexture.active;
            try {
                Render(target, model, background, DefaultYaw, DefaultPitch, 0.9f);
                RenderTexture.active = target;
                image.ReadPixels(new Rect(0, 0, size, size), 0, 0);
                return image.EncodeToPNG();
            } finally {
                RenderTexture.active = active;
                target.Release();
                Object.DestroyImmediate(target);
                Object.DestroyImmediate(image);
            }
        }

        public void Dispose() {
            Object.DestroyImmediate(_material);
            Object.DestroyImmediate(_ground);
        }
    }
}
