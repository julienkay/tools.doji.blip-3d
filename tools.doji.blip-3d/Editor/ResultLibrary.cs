using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using UnityEditor;
using UnityEngine;

namespace Doji.AI.Blip3D.Editor {

    /// <summary>What the user asks for: a prompt or pictures, and the options.</summary>
    [Serializable]
    internal sealed class GenerationInput {
        public bool UseImages;
        public string Prompt = "";

        /// <summary>The paths of the pictures, relative to the project if they are in it.</summary>
        public List<string> Images = new();
        public GenerationQuality Quality;
        public GenerationSpeed Speed;
        public int Seed = 1;
        public int MaxTriangles = GenerationSettings.DefaultMaxTriangles;
        public int TextureSize = GenerationSettings.DefaultTextureSize;

        public bool IsComplete => UseImages ? Images.Count > 0 : !string.IsNullOrWhiteSpace(Prompt);

        public GenerationSettings Settings => new() {
            Quality = Quality, Speed = Speed, Seed = Seed, MaxTriangles = MaxTriangles, TextureSize = TextureSize
        };

        public GenerationInput Clone() {
            var clone = (GenerationInput)MemberwiseClone();
            clone.Images = new List<string>(Images);
            return clone;
        }

        /// <summary>A short name for people: the prompt, or the name of the first picture.</summary>
        public string Title => UseImages ? Path.GetFileNameWithoutExtension(Images.FirstOrDefault() ?? "") : Prompt.Trim();
    }

    /// <summary>The generated objects of this project, newest first, and the folder they go to.</summary>
    [FilePath("UserSettings/Doji.Blip3D.asset", FilePathAttribute.Location.ProjectFolder)]
    internal sealed class ResultLibrary : ScriptableSingleton<ResultLibrary> {

        [Serializable]
        public sealed class Result {
            public string Guid;
            public GenerationInput Input;

            public string AssetPath => AssetDatabase.GUIDToAssetPath(Guid);

            public GameObject Asset => AssetDatabase.LoadAssetAtPath<GameObject>(AssetPath);
        }

        private const string DefaultFolder = "Assets/BLIP-3D";
        private const string ThumbnailFolder = "Library/Doji.Blip3D";
        private const int ThumbnailSize = 128, MaxNameLength = 40;
        private static readonly Color s_thumbnailBackground = new(0.13f, 0.13f, 0.13f);

        [SerializeField] private List<Result> _results = new();
        [SerializeField] private string _folder = DefaultFolder;

        private readonly Dictionary<string, Texture2D> _thumbnails = new();

        public IReadOnlyList<Result> Results => _results;

        /// <summary>The folder for new objects, a path below Assets.</summary>
        public string Folder {
            get => _folder;
            set {
                _folder = value;
                Save(true);
            }
        }

        /// <summary>Forgets the results whose asset is gone.</summary>
        /// <returns>Whether there was one.</returns>
        public bool RemoveMissing() {
            bool removed = _results.RemoveAll(r => string.IsNullOrEmpty(r.AssetPath) || !File.Exists(r.AssetPath)) > 0;
            if (removed) {
                Save(true);
            }
            return removed;
        }

        /// <summary>A free path for a new object, named after its input. Makes the folder.</summary>
        public string NewAssetPath(GenerationInput input) {
            Directory.CreateDirectory(_folder);
            return AssetDatabase.GenerateUniqueAssetPath($"{_folder}/{FileName(input.Title)}.glb");
        }

        /// <summary>The first words of <paramref name="title"/> that fit, without the characters that a file name cannot
        /// have.</summary>
        internal static string FileName(string title) {
            var name = new StringBuilder();
            foreach (string word in title.Split((char[])null, StringSplitOptions.RemoveEmptyEntries)) {
                string clean = new(word.Where(c => char.IsLetterOrDigit(c) || c is '-' or '_').ToArray());
                if (clean.Length == 0) {
                    continue;
                }
                if (name.Length > 0 && name.Length + 1 + clean.Length > MaxNameLength) {
                    break;
                }
                name.Append(name.Length > 0 ? " " : "").Append(clean);
            }
            return name.Length == 0 ? "Object" : name.ToString(0, Math.Min(name.Length, MaxNameLength));
        }

        public Result Add(string assetPath, GenerationInput input) {
            var result = new Result { Guid = AssetDatabase.AssetPathToGUID(assetPath), Input = input };
            _results.Insert(0, result);
            Save(true);
            return result;
        }

        public void Delete(Result result) {
            AssetDatabase.MoveAssetToTrash(result.AssetPath);
            _results.Remove(result);
            Save(true);
        }

        /// <summary>The picture of a result. Draws it the first time and keeps it in the Library folder.</summary>
        public Texture2D Thumbnail(Result result) {
            if (_thumbnails.TryGetValue(result.Guid, out var thumbnail) && thumbnail != null) {
                return thumbnail;
            }
            string path = $"{ThumbnailFolder}/{result.Guid}.png";
            if (!File.Exists(path)) {
                var model = result.Asset != null ? ObjectModel.FromAsset(result.Asset) : null;
                if (model == null) {
                    return null;
                }
                using var renderer = new ObjectRenderer();
                Directory.CreateDirectory(ThumbnailFolder);
                File.WriteAllBytes(path, renderer.RenderThumbnail(model, s_thumbnailBackground, ThumbnailSize));
            }
            thumbnail = new Texture2D(2, 2) { hideFlags = HideFlags.HideAndDontSave };
            thumbnail.LoadImage(File.ReadAllBytes(path), true);
            _thumbnails[result.Guid] = thumbnail;
            return thumbnail;
        }
    }
}
