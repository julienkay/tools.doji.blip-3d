using System;
using System.Linq;
using UnityEditor;
using UnityEngine;
using UnityEngine.UIElements;

namespace Doji.AI.Blip3D.Editor {

    /// <summary>
    /// <c>Window &gt; AI &gt; BLIP-3D</c>: makes textured objects from a prompt or pictures, and keeps the results at hand.
    /// </summary>
    /// <remarks>
    /// The view shows either one result or the preview of the running <see cref="GenerationSession"/>. Each result is a GLB
    /// asset in the project, which the user drags from the strip into a scene.
    /// </remarks>
    public sealed class Blip3DWindow : EditorWindow, IHasCustomMenu {

        private const string StylePath = "Packages/tools.doji.blip-3d/Editor/UI/Blip3D.uss";

        // Below this width the options move under the view.
        private const float NarrowWidth = 600;

        // The unwrap blocks the Editor, and its time grows faster than the number of triangles: above this limit for much
        // longer than ten seconds.
        private const int MinTriangles = 1_000, MaxTriangles = 300_000;
        private static readonly int[] s_textureSizes = { 1024, 2048, 4096 };

        [SerializeField] private GenerationInput _input = new();
        [SerializeField] private bool _randomSeed = true;
        [SerializeField] private bool _showAdvanced;
        [SerializeField] private string _selected;

        // Whether the view shows the running generation instead of the selected result.
        private bool _showRun;
        private ObjectModel _model;
        private string _modelGuid;

        private VisualElement _root, _options, _run, _runFill, _actions, _strip, _problem, _empty;
        private TextField _prompt;
        private ImageSlots _images;
        private IntegerField _seed, _triangles;
        private Button _dice, _generate, _cancel;
        private Label _runStage, _runTime, _problemText;
        private Action<int> _selectSource, _selectQuality, _selectSpeed, _selectTextureSize;
        private ObjectView _view;

        private static GenerationSession Session => GenerationSession.Current;

        [MenuItem("Window/AI/BLIP-3D")]
        public static void Open() {
            var window = GetWindow<Blip3DWindow>();
            window.titleContent = new GUIContent("BLIP-3D", EditorGUIUtility.IconContent("PreMatCube").image);
            window.minSize = new Vector2(300, 480);
        }

        public void AddItemsToMenu(GenericMenu menu) {
            menu.AddItem(new GUIContent("Output Folder…"), false, ChooseOutputFolder);
            menu.AddItem(new GUIContent("Model Folder…"), GenerationSession.ModelFolder.Length > 0, () => {
                string folder = EditorUtility.OpenFolderPanel("Folder with the GGUF files", GenerationSession.ModelFolder, "");
                if (folder.Length > 0) {
                    GenerationSession.ModelFolder = folder;
                }
            });
            if (GenerationSession.ModelFolder.Length > 0) {
                menu.AddItem(new GUIContent("Use Models of AI Model Hub"), false, () => GenerationSession.ModelFolder = "");
            }
        }

        private static void ChooseOutputFolder() {
            var library = ResultLibrary.instance;
            string folder = EditorUtility.OpenFolderPanel("Folder for new objects", AssetDatabase.IsValidFolder(library.Folder) ? library.Folder : "Assets", "");
            if (folder.Length == 0) {
                return;
            }
            string relative = FileUtil.GetProjectRelativePath(folder);
            if (relative == "Assets" || relative.StartsWith("Assets/")) {
                library.Folder = relative;
            } else {
                EditorUtility.DisplayDialog("BLIP-3D", "Choose a folder below the Assets folder of this project.", "OK");
            }
        }

        private void OnEnable() {
            GenerationSession.Changed += OnSessionChanged;
            GenerationSession.Finished += OnFinished;
            _showRun = Session != null;
        }

        private void OnDisable() {
            GenerationSession.Changed -= OnSessionChanged;
            GenerationSession.Finished -= OnFinished;
        }

        private void OnFocus() {
            if (_root != null && ResultLibrary.instance.RemoveMissing()) {
                RebuildStrip();
                UpdateView();
            }
        }

        // Layout

        private void CreateGUI() {
            _root = new VisualElement();
            _root.AddToClassList("blip");
            _root.EnableInClassList("blip--light", !EditorGUIUtility.isProSkin);
            _root.styleSheets.Add(AssetDatabase.LoadAssetAtPath<StyleSheet>(StylePath));
            _root.RegisterCallback<GeometryChangedEvent>(e => _root.EnableInClassList("blip--narrow", e.newRect.width < NarrowWidth));
            rootVisualElement.Add(_root);

            _root.Add(BuildSidebar());
            _root.Add(BuildStage());

            var drop = new VisualElement { pickingMode = PickingMode.Ignore };
            drop.AddToClassList("blip-drop");
            _root.Add(drop);
            RegisterDrop();

            _root.schedule.Execute(UpdateTime).Every(1000);
            ResultLibrary.instance.RemoveMissing();
            ApplyInput();
            RebuildStrip();
            OnSessionChanged();
        }

        private VisualElement BuildSidebar() {
            var sidebar = new VisualElement();
            sidebar.AddToClassList("blip-sidebar");

            _options = new ScrollView(ScrollViewMode.Vertical) { horizontalScrollerVisibility = ScrollerVisibility.Hidden };
            _options.AddToClassList("blip-options");
            sidebar.Add(_options);

            var source = Segmented(new[] { "Text", "Pictures" }, i => {
                _input.UseImages = i == 1;
                UpdateInput();
            }, out _selectSource);
            source.AddToClassList("blip-source");
            _options.Add(source);

            _prompt = new TextField { multiline = true, verticalScrollerVisibility = ScrollerVisibility.Auto };
            _prompt.textEdition.placeholder = "Describe an object, such as a weathered brass telescope";
            _prompt.AddToClassList("blip-prompt");
            _prompt.RegisterValueChangedCallback(e => {
                _input.Prompt = e.newValue;
                UpdateInput();
            });
            _prompt.RegisterCallback<KeyDownEvent>(e => {
                if (e.keyCode is KeyCode.Return or KeyCode.KeypadEnter && e.actionKey) {
                    Generate();
                    e.StopImmediatePropagation();
                }
            }, TrickleDown.TrickleDown);
            _options.Add(_prompt);

            _images = new ImageSlots();
            _images.Changed += () => {
                _input.Images = _images.Paths.ToList();
                UpdateInput();
            };
            _options.Add(_images);

            _options.Add(Row("Detail", Segmented(new[] { "Standard", "High" }, i => {
                _input.Quality = (GenerationQuality)i;
                UpdateInput();
            }, out _selectQuality), "High doubles the resolution of the shape. It takes many times longer, and needs a GPU with 8 GB or more."));

            _options.Add(Row("Speed", Segmented(new[] { "Standard", "Fast" }, i => _input.Speed = (GenerationSpeed)i, out _selectSpeed),
                "Fast takes half the steps in each flow. The object takes about half the time, with less detail."));

            _seed = new IntegerField { isDelayed = true };
            _seed.RegisterValueChangedCallback(e => {
                _input.Seed = e.newValue;
                SetRandomSeed(false);
            });
            _dice = IconButton(GlyphShape.Dice, () => SetRandomSeed(!_randomSeed), "New seed for each object");
            var seed = new VisualElement();
            seed.AddToClassList("blip-number");
            seed.Add(_seed);
            seed.Add(_dice);
            _options.Add(Row("Seed", seed, "The same input and seed give the same object."));
            _options.Add(BuildAdvanced());

            var footer = new VisualElement();
            footer.AddToClassList("blip-footer");
            sidebar.Add(footer);

            _problem = new VisualElement();
            _problem.AddToClassList("blip-problem");
            _problemText = new Label();
            _problem.Add(_problemText);
            _problem.Add(IconButton(GlyphShape.Cross, GenerationSession.ClearError, "Dismiss"));
            footer.Add(_problem);

            _generate = new Button(Generate) { text = "Generate" };
            _generate.AddToClassList("blip-primary");
            footer.Add(_generate);

            _run = new VisualElement();
            _run.AddToClassList("blip-run");
            var line = new VisualElement();
            line.AddToClassList("blip-run__line");
            _runStage = new Label();
            _runStage.AddToClassList("blip-run__stage");
            _runTime = new Label();
            _runTime.AddToClassList("blip-run__time");
            _cancel = new Button(() => Session?.Cancel()) { text = "Cancel" };
            _cancel.AddToClassList("blip-run__cancel");
            line.Add(_runStage);
            line.Add(_runTime);
            line.Add(_cancel);
            _run.Add(line);
            var track = new VisualElement();
            track.AddToClassList("blip-run__track");
            _runFill = new VisualElement();
            _runFill.AddToClassList("blip-run__fill");
            track.Add(_runFill);
            _run.Add(track);
            footer.Add(_run);
            return sidebar;
        }

        private VisualElement BuildAdvanced() {
            var advanced = new Foldout { text = "Advanced", value = _showAdvanced };
            advanced.AddToClassList("blip-advanced");
            advanced.RegisterValueChangedCallback(e => {
                if (e.target == advanced) {
                    _showAdvanced = e.newValue;
                }
            });

            _triangles = new IntegerField { isDelayed = true };
            _triangles.RegisterValueChangedCallback(e => {
                _input.MaxTriangles = Mathf.Clamp(e.newValue, MinTriangles, MaxTriangles);
                _triangles.SetValueWithoutNotify(_input.MaxTriangles);
            });
            var triangles = new VisualElement();
            triangles.AddToClassList("blip-number");
            triangles.Add(_triangles);
            advanced.Add(Row("Max triangles", triangles, "Fewer triangles make a lighter asset with less detail."));

            advanced.Add(Row("Texture size", Segmented(s_textureSizes.Select(s => s.ToString()).ToArray(),
                i => _input.TextureSize = s_textureSizes[i], out _selectTextureSize),
                "The side of each texture in pixels. Twice the size takes four times the memory."));
            return advanced;
        }

        private VisualElement BuildStage() {
            var stage = new VisualElement();
            stage.AddToClassList("blip-stage");

            _view = new ObjectView();
            stage.Add(_view);

            _empty = new Glyph(GlyphShape.Cube);
            _empty.AddToClassList("blip-empty");
            _view.Add(_empty);

            _actions = new VisualElement { pickingMode = PickingMode.Ignore };
            _actions.AddToClassList("blip-actions");
            _actions.Add(new Button(() => AddToScene(Selected)) { text = "Add to Scene" });
            _actions.Add(IconButton(GlyphShape.Locate, () => ShowInProject(Selected), "Show in Project"));
            _view.Add(_actions);

            var strip = new ScrollView(ScrollViewMode.Horizontal) { verticalScrollerVisibility = ScrollerVisibility.Hidden };
            strip.AddToClassList("blip-strip");
            _strip = strip;
            stage.Add(strip);
            return stage;
        }

        private static VisualElement Row(string label, VisualElement field, string tooltip) {
            var row = new VisualElement { tooltip = tooltip };
            row.AddToClassList("blip-row");
            var text = new Label(label);
            text.AddToClassList("blip-row__label");
            row.Add(text);
            row.Add(field);
            return row;
        }

        private static Button IconButton(GlyphShape shape, Action action, string tooltip) {
            var button = new Button(action) { tooltip = tooltip };
            button.AddToClassList("blip-icon-button");
            button.Add(new Glyph(shape));
            return button;
        }

        /// <param name="onChange">Called when the user chooses another segment.</param>
        /// <param name="select">Chooses a segment without calling <paramref name="onChange"/>.</param>
        private static VisualElement Segmented(string[] labels, Action<int> onChange, out Action<int> select) {
            var group = new VisualElement();
            group.AddToClassList("blip-segmented");
            var buttons = new Button[labels.Length];
            void Select(int index) {
                for (int i = 0; i < buttons.Length; i++) {
                    buttons[i].EnableInClassList("blip-segmented--on", i == index);
                }
            }
            for (int i = 0; i < labels.Length; i++) {
                int index = i;
                buttons[i] = new Button(() => {
                    Select(index);
                    onChange(index);
                }) { text = labels[i] };
                group.Add(buttons[i]);
            }
            select = Select;
            return group;
        }

        private static void Show(VisualElement element, bool visible) =>
            element.style.display = visible ? DisplayStyle.Flex : DisplayStyle.None;

        // Input

        private void RegisterDrop() {
            _root.RegisterCallback<DragUpdatedEvent>(_ => {
                // A result from the strip is on its way out of the window.
                bool pictures = InputImage.Dragged().Any();
                DragAndDrop.visualMode = pictures ? DragAndDropVisualMode.Copy : DragAndDropVisualMode.Rejected;
                _root.EnableInClassList("blip--drag", pictures);
            });
            _root.RegisterCallback<DragLeaveEvent>(_ => _root.RemoveFromClassList("blip--drag"));
            _root.RegisterCallback<DragExitedEvent>(_ => _root.RemoveFromClassList("blip--drag"));
            _root.RegisterCallback<DragPerformEvent>(_ => {
                _root.RemoveFromClassList("blip--drag");
                var dropped = InputImage.Dragged().ToArray();
                if (dropped.Length > 0) {
                    DragAndDrop.AcceptDrag();
                    _input.UseImages = true;
                    _images.Add(dropped);
                    ApplyInput();
                }
            });
        }

        /// <summary>Shows <see cref="_input"/> in the fields.</summary>
        private void ApplyInput() {
            _selectSource(_input.UseImages ? 1 : 0);
            _prompt.SetValueWithoutNotify(_input.Prompt);
            if (!_images.Paths.SequenceEqual(_input.Images)) {
                _images.Set(_input.Images);
            }
            _selectQuality((int)_input.Quality);
            _selectSpeed((int)_input.Speed);
            _seed.SetValueWithoutNotify(_input.Seed);
            _triangles.SetValueWithoutNotify(_input.MaxTriangles);
            _selectTextureSize(Array.IndexOf(s_textureSizes, _input.TextureSize));
            SetRandomSeed(_randomSeed);
            UpdateInput();
        }

        private void UpdateInput() {
            Show(_prompt, !_input.UseImages);
            Show(_images, _input.UseImages);
            _generate.SetEnabled(_input.IsComplete && SystemInfo.supportsComputeShaders);
            _generate.tooltip = SystemInfo.supportsComputeShaders ? "" : "BLIP-3D needs a GPU with compute shaders.";
        }

        private void SetRandomSeed(bool random) {
            _randomSeed = random;
            _dice.EnableInClassList("blip-icon-button--on", random);
        }

        private void Generate() {
            if (!_generate.enabledSelf || Session != null) {
                return;
            }
            if (_randomSeed) {
                _input.Seed = UnityEngine.Random.Range(1, 1_000_000);
                _seed.SetValueWithoutNotify(_input.Seed);
            }
            _showRun = true;
            GenerationSession.Start(_input);
        }

        // Run

        private void OnSessionChanged() {
            if (_root == null) {
                return;
            }
            bool running = Session != null;
            if (_root.ClassListContains("blip--running") != running) {
                _root.EnableInClassList("blip--running", running);
                _showRun = running && _showRun;
                RebuildStrip();
            }
            Show(_generate, !running);
            Show(_run, running);
            Show(_problem, GenerationSession.Error != null);
            _problemText.text = GenerationSession.Error;
            if (running) {
                _runStage.text = Session.IsCancelling ? "Stopping" : StageName(Session.Progress.Stage);
                _runFill.style.width = Length.Percent(100 * BarFraction(Session.Progress));
                _cancel.SetEnabled(!Session.IsCancelling);
            } else {
                _runFill.style.width = 0;
            }
            UpdateTime();
            UpdateView();
        }

        private static float BarFraction(GenerationProgress progress) =>
            progress.Stage == GenerationStage.Models ? progress.StageFraction : progress.Fraction;

        private static string StageName(GenerationStage stage) => stage switch {
            GenerationStage.Models => "Getting the models",
            GenerationStage.Input => "Reading the input",
            GenerationStage.Structure => "Finding the form",
            GenerationStage.Shape => "Shaping",
            GenerationStage.Texture => "Painting",
            _ => "Building the mesh",
        };

        private void UpdateTime() {
            double? left = Session == null || Session.IsCancelling ? null : Session.SecondsLeft;
            _runTime.text = left is { } seconds ? TimeText(seconds) : "";
        }

        internal static string TimeText(double seconds) =>
            seconds >= 90 ? $"{Math.Round(seconds / 60):0} min left" : seconds >= 10 ? $"{Math.Ceiling(seconds / 10) * 10:0} s left" : "";

        private void OnFinished(ResultLibrary.Result result) {
            if (_root == null) {
                return;
            }
            // A user who looks at another result keeps it.
            if (_showRun || Selected == null) {
                _selected = result.Guid;
            }
            _showRun = false;
            RebuildStrip();
            UpdateView();
        }

        // Results

        private ResultLibrary.Result Selected => ResultLibrary.instance.Results.FirstOrDefault(r => r.Guid == _selected)
            ?? ResultLibrary.instance.Results.FirstOrDefault();

        private void UpdateView() {
            var result = _showRun ? null : Selected;
            if (result?.Guid != _modelGuid) {
                var asset = result?.Asset;
                _model = asset != null ? ObjectModel.FromAsset(asset) : null;
                _modelGuid = _model != null ? result.Guid : null;
            }
            _view.Model = _showRun ? Session?.Preview : _model;
            Show(_actions, _model != null && !_showRun);
            Show(_empty, _view.Model == null);
            _empty.EnableInClassList("blip-empty--busy", _showRun);
        }

        private void RebuildStrip() {
            _strip.Clear();
            var results = ResultLibrary.instance.Results;
            Show(_strip, results.Count + (Session != null ? 1 : 0) > 1);
            if (Session != null) {
                var tile = StripTile(_showRun, () => _showRun = true);
                tile.AddToClassList("blip-tile--running");
                tile.Add(new Glyph(GlyphShape.Cube));
                tile.tooltip = Session.Input.Title;
                _strip.Add(tile);
            }
            foreach (var result in results) {
                _strip.Add(ResultTile(result));
            }
        }

        private VisualElement StripTile(bool selected, Action select) {
            var tile = new VisualElement { focusable = true };
            tile.AddToClassList("blip-tile");
            tile.EnableInClassList("blip-tile--selected", selected);
            void Choose() {
                select();
                foreach (var other in _strip.Children()) {
                    other.EnableInClassList("blip-tile--selected", other == tile);
                }
                UpdateView();
            }
            tile.RegisterCallback<PointerDownEvent>(e => {
                if (e.button == 0) {
                    Choose();
                }
            });
            tile.RegisterCallback<NavigationSubmitEvent>(_ => Choose());
            return tile;
        }

        private VisualElement ResultTile(ResultLibrary.Result result) {
            var tile = StripTile(!_showRun && result == Selected, () => {
                _showRun = false;
                _selected = result.Guid;
            });
            tile.tooltip = result.Input.Title;
            tile.style.backgroundImage = ResultLibrary.instance.Thumbnail(result);
            tile.AddManipulator(new ContextualMenuManipulator(e => {
                e.menu.AppendAction("Add to Scene", _ => AddToScene(result));
                e.menu.AppendAction("Show in Project", _ => ShowInProject(result));
                e.menu.AppendAction("Use Its Input", _ => UseInput(result));
                e.menu.AppendSeparator();
                e.menu.AppendAction("Delete", _ => Delete(result));
            }));

            Vector3? pressed = null;
            tile.RegisterCallback<PointerDownEvent>(e => pressed = e.button == 0 ? e.position : null);
            tile.RegisterCallback<PointerUpEvent>(_ => pressed = null);
            tile.RegisterCallback<PointerLeaveEvent>(_ => pressed = null);
            tile.RegisterCallback<PointerMoveEvent>(e => {
                var asset = result.Asset;
                if (pressed is { } start && asset != null && (e.position - start).magnitude > 5) {
                    pressed = null;
                    DragAndDrop.PrepareStartDrag();
                    DragAndDrop.objectReferences = new UnityEngine.Object[] { asset };
                    DragAndDrop.paths = new[] { result.AssetPath };
                    DragAndDrop.StartDrag(asset.name);
                }
            });
            return tile;
        }

        private static void AddToScene(ResultLibrary.Result result) {
            var asset = result?.Asset;
            if (asset == null) {
                return;
            }
            var instance = (GameObject)PrefabUtility.InstantiatePrefab(asset);
            GameObjectUtility.EnsureUniqueNameForSibling(instance);
            if (SceneView.lastActiveSceneView != null) {
                instance.transform.position = SceneView.lastActiveSceneView.pivot;
            }
            Undo.RegisterCreatedObjectUndo(instance, $"Add {asset.name}");
            Selection.activeGameObject = instance;
        }

        private static void ShowInProject(ResultLibrary.Result result) {
            if (result?.Asset is { } asset && asset != null) {
                EditorUtility.FocusProjectWindow();
                Selection.activeObject = asset;
                EditorGUIUtility.PingObject(asset);
            }
        }

        private void UseInput(ResultLibrary.Result result) {
            _input = result.Input.Clone();
            _randomSeed = false;
            ApplyInput();
        }

        private void Delete(ResultLibrary.Result result) {
            if (EditorUtility.DisplayDialog("BLIP-3D", $"Move {result.AssetPath} to the trash?", "Move to Trash", "Cancel")) {
                ResultLibrary.instance.Delete(result);
                RebuildStrip();
                UpdateView();
            }
        }
    }
}
