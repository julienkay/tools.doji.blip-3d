# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](http://keepachangelog.com/en/1.0.0/)
and this project adheres to [Semantic Versioning](http://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `GenerationSettings.Speed` and the **Speed** option of the window. `GenerationSpeed.Fast` takes 12 sampling steps in each flow instead of 24, so the flows take about half the time.

### Changed

- The mesh steps that need only the shape (extraction, remeshing, simplification and unwrapping) run on the CPU while the texture flow runs on the GPU. Only the texture bake is left after the texture flow, so a generation takes less time.
- The parts of the remeshed shell that face inward, inside the object, are removed before the simplification. TRELLIS.2 keeps them. They took about a quarter of the faces and of the texture atlas, and no view reaches them.

## [0.1.0] - 2026-12-20

### Added

- Initial release.
