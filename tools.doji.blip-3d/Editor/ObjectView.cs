using UnityEngine;
using UnityEngine.UIElements;

namespace Doji.AI.Blip3D.Editor {

    /// <summary>Shows an object that the user turns by dragging and zooms with the wheel. A double click resets the view.</summary>
    internal sealed class ObjectView : VisualElement {

        private const float DegreesPerPoint = 0.4f;

        private ObjectRenderer _renderer;
        private RenderTexture _target;
        private ObjectModel _model;
        private float _yaw = ObjectRenderer.DefaultYaw, _pitch = ObjectRenderer.DefaultPitch, _distance = 1;

        public ObjectView() {
            AddToClassList("blip-view");
            RegisterCallback<GeometryChangedEvent>(_ => Draw());
            RegisterCallback<CustomStyleResolvedEvent>(_ => Draw());
            RegisterCallback<DetachFromPanelEvent>(_ => Release());
            RegisterCallback<PointerDownEvent>(OnPointerDown);
            RegisterCallback<PointerMoveEvent>(OnPointerMove);
            RegisterCallback<PointerUpEvent>(e => this.ReleasePointer(e.pointerId));
            RegisterCallback<WheelEvent>(e => {
                if (_model != null) {
                    _distance = Mathf.Clamp(_distance * Mathf.Exp(0.05f * e.delta.y), 0.3f, 2.5f);
                    Draw();
                    e.StopPropagation();
                }
            });
        }

        /// <summary>The object to show, or null. The view keeps its direction when the object changes.</summary>
        public ObjectModel Model {
            get => _model;
            set {
                if (_model != value) {
                    _model = value;
                    EnableInClassList("blip-view--object", value != null);
                    Draw();
                }
            }
        }

        private void OnPointerDown(PointerDownEvent e) {
            if (_model == null || e.target != this) {
                return;
            }
            if (e.clickCount == 2) {
                (_yaw, _pitch, _distance) = (ObjectRenderer.DefaultYaw, ObjectRenderer.DefaultPitch, 1);
                Draw();
                return;
            }
            this.CapturePointer(e.pointerId);
        }

        private void OnPointerMove(PointerMoveEvent e) {
            if (_model != null && this.HasPointerCapture(e.pointerId)) {
                _yaw += e.deltaPosition.x * DegreesPerPoint;
                _pitch = Mathf.Clamp(_pitch + e.deltaPosition.y * DegreesPerPoint, -89, 89);
                Draw();
            }
        }

        private void Draw() {
            if (panel == null || !(contentRect.width >= 1) || !(contentRect.height >= 1)) {
                return;
            }
            if (_model == null) {
                style.backgroundImage = StyleKeyword.None;
                return;
            }
            float scale = scaledPixelsPerPoint;
            int width = Mathf.Max(1, Mathf.RoundToInt(contentRect.width * scale));
            int height = Mathf.Max(1, Mathf.RoundToInt(contentRect.height * scale));
            if (_target == null || _target.width != width || _target.height != height) {
                ReleaseTarget();
                _target = ObjectRenderer.CreateTarget(width, height);
            }
            _renderer ??= new ObjectRenderer();
            _renderer.Render(_target, _model, resolvedStyle.backgroundColor, _yaw, _pitch, _distance);
            style.backgroundImage = Background.FromRenderTexture(_target);
            MarkDirtyRepaint();
        }

        private void ReleaseTarget() {
            if (_target != null) {
                _target.Release();
                Object.DestroyImmediate(_target);
                _target = null;
            }
        }

        private void Release() {
            style.backgroundImage = StyleKeyword.None;
            ReleaseTarget();
            _renderer?.Dispose();
            _renderer = null;
        }
    }
}
