using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.UIElements;
using Object = UnityEngine.Object;

namespace Doji.AI.Blip3D.Editor {

    /// <summary>
    /// The pictures of the object: one large field while there is none, then a tile for each picture and one to add more.
    /// </summary>
    internal sealed class ImageSlots : VisualElement {

        private readonly List<string> _paths = new();
        private readonly List<Texture2D> _textures = new();

        /// <summary>Raised when the user adds or removes a picture.</summary>
        public event Action Changed;

        public IReadOnlyList<string> Paths => _paths;

        public ImageSlots() {
            AddToClassList("blip-images");
            RegisterCallback<DetachFromPanelEvent>(_ => DestroyTextures());
            RegisterCallback<AttachToPanelEvent>(_ => Build());
        }

        /// <summary>Shows other pictures, without raising <see cref="Changed"/>. Leaves out files that cannot be read.</summary>
        public void Set(IEnumerable<string> paths) {
            _paths.Clear();
            _paths.AddRange(paths);
            Build();
        }

        /// <summary>Adds pictures up to the largest number.</summary>
        public void Add(IEnumerable<string> paths) {
            int before = _paths.Count;
            _paths.AddRange(paths.Where(p => !_paths.Contains(p)).Take(ConditionEncoder.MaxViews - _paths.Count).ToArray());
            if (_paths.Count != before) {
                Build();
                Changed?.Invoke();
            }
        }

        private void Build() {
            DestroyTextures();
            Clear();
            if (panel == null) {
                return;
            }
            foreach (string path in _paths.ToArray()) {
                var texture = InputImage.Load(path);
                if (texture == null) {
                    _paths.Remove(path);
                    continue;
                }
                _textures.Add(texture);
                Add(Tile(path, texture));
            }
            EnableInClassList("blip-images--empty", _paths.Count == 0);
            EnableInClassList("blip-images--single", _paths.Count == 1);
            if (_paths.Count < ConditionEncoder.MaxViews) {
                var add = new Button(Browse) { tooltip = "Up to four views of one object, best on a transparent background" };
                add.AddToClassList("blip-images__add");
                add.Add(new Glyph(GlyphShape.Plus));
                if (_paths.Count == 0) {
                    add.Add(new Label("Drop or choose pictures"));
                }
                Add(add);
            }
        }

        private VisualElement Tile(string path, Texture2D texture) {
            var tile = new VisualElement { tooltip = Path.GetFileName(path) };
            tile.AddToClassList("blip-images__tile");
            tile.style.backgroundImage = texture;
            var remove = new Button(() => {
                _paths.Remove(path);
                Build();
                Changed?.Invoke();
            }) { tooltip = "Remove" };
            remove.AddToClassList("blip-images__remove");
            remove.Add(new Glyph(GlyphShape.Cross));
            tile.Add(remove);
            return tile;
        }

        private void Browse() {
            string path = EditorUtility.OpenFilePanelWithFilters("Picture of the object", "", new[] { "Pictures", InputImage.Extensions });
            if (!string.IsNullOrEmpty(path)) {
                Add(new[] { InputImage.ToProjectPath(path) });
            }
        }

        private void DestroyTextures() {
            foreach (var texture in _textures) {
                Object.DestroyImmediate(texture);
            }
            _textures.Clear();
        }
    }
}
