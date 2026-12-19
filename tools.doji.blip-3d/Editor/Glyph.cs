using UnityEngine;
using UnityEngine.UIElements;

namespace Doji.AI.Blip3D.Editor {

    internal enum GlyphShape { Plus, Cross, Dice, Cube, Locate }

    /// <summary>A line icon in the text color of its element, sharp at every scale.</summary>
    internal sealed class Glyph : VisualElement {

        private readonly GlyphShape _shape;

        public Glyph(GlyphShape shape) {
            _shape = shape;
            pickingMode = PickingMode.Ignore;
            AddToClassList("blip-glyph");
            generateVisualContent += Draw;
        }

        private void Draw(MeshGenerationContext context) {
            float size = Mathf.Min(contentRect.width, contentRect.height);
            if (!(size > 0)) {
                return;
            }
            var origin = contentRect.center - new Vector2(size, size) / 2;
            Vector2 At(float x, float y) => origin + new Vector2(x, y) * (size / 16);
            var painter = context.painter2D;
            painter.strokeColor = painter.fillColor = resolvedStyle.color;
            painter.lineWidth = Mathf.Clamp(size / 16, 1.2f, 2f);
            painter.lineCap = LineCap.Round;
            painter.lineJoin = LineJoin.Round;

            void Line(bool closed, params Vector2[] points) {
                painter.BeginPath();
                painter.MoveTo(points[0]);
                for (int i = 1; i < points.Length; i++) {
                    painter.LineTo(points[i]);
                }
                if (closed) {
                    painter.ClosePath();
                }
                painter.Stroke();
            }

            void Dot(float x, float y, float radius) {
                painter.BeginPath();
                painter.Arc(At(x, y), radius * size / 16, 0, 360);
                painter.Fill();
            }

            switch (_shape) {
                case GlyphShape.Plus:
                    Line(false, At(8, 3), At(8, 13));
                    Line(false, At(3, 8), At(13, 8));
                    break;
                case GlyphShape.Cross:
                    Line(false, At(4, 4), At(12, 12));
                    Line(false, At(12, 4), At(4, 12));
                    break;
                case GlyphShape.Dice:
                    painter.BeginPath();
                    painter.MoveTo(At(8, 2.5f));
                    painter.ArcTo(At(13.5f, 2.5f), At(13.5f, 8), 2.5f * size / 16);
                    painter.ArcTo(At(13.5f, 13.5f), At(8, 13.5f), 2.5f * size / 16);
                    painter.ArcTo(At(2.5f, 13.5f), At(2.5f, 8), 2.5f * size / 16);
                    painter.ArcTo(At(2.5f, 2.5f), At(8, 2.5f), 2.5f * size / 16);
                    painter.ClosePath();
                    painter.Stroke();
                    Dot(5.6f, 5.6f, 1.1f);
                    Dot(8, 8, 1.1f);
                    Dot(10.4f, 10.4f, 1.1f);
                    break;
                case GlyphShape.Cube:
                    Line(true, At(8, 1.5f), At(13.8f, 4.7f), At(13.8f, 11.3f), At(8, 14.5f), At(2.2f, 11.3f), At(2.2f, 4.7f));
                    Line(false, At(2.2f, 4.7f), At(8, 8), At(13.8f, 4.7f));
                    Line(false, At(8, 8), At(8, 14.5f));
                    break;
                case GlyphShape.Locate:
                    Line(true, At(2, 4), At(6.2f, 4), At(7.8f, 5.8f), At(14, 5.8f), At(14, 12.8f), At(2, 12.8f));
                    break;
            }
        }
    }
}
