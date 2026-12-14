# AGENTS.md

`tools.doji.blip-3d`: Text-, image- and multi-view-to-3D generation with PBR materials in Unity, running BLIP-3D on Inference Engine.

Unity 6000.6 for development; `tools.doji.blip-3d/package.json` sets the minimum supported version.

## Layout

From the companion project, the repository root is `../..`.

- `tools.doji.blip-3d/`: the UPM package.
  - `Runtime/`: assembly `Doji.Blip3D`, namespace `Doji.AI.Blip3D`. Players compile it, so editor code goes in `Editor/`.
  - `Tests/Editor/`: EditMode tests, grouped like the package folders.
  - `Samples~/`: samples users import from the Package Manager.
- `projects/BLIP-3D/`: the companion project. It references the package with a local `file:` path. Open, test, and build from here.
- `docs/`: user documentation (DocFX). Maintainer notes go in `internal-docs/`.
