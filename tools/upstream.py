"""Imports of the upstream BLIP-3D and TRELLIS.2 code, without their package __init__ files.

The top-level __init__ of trellis2 imports the pipelines, renderers and CUDA extensions. The flow and decoder modules
need only torch, so this file registers empty parent packages that point at the source folders, and the modules load
from there. The sources are the pinned clones in .cache/src (see internal-docs/porting-plan.md).
"""
import importlib
import os
import sys
import types

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, ".cache", "src")
TRELLIS2 = os.path.join(SRC, "TRELLIS.2")
BLIP3D = os.path.join(SRC, "BLIP-3D")

TRELLIS2_COMMIT = "75fbf0183001ed9876c8dbb35de6b68552ee08bd"
BLIP3D_COMMIT = "a9a4fa5c7cff5b072eef8af83553d636c07e592d"

os.environ.setdefault("ATTN_BACKEND", "sdpa")
os.environ.setdefault("SPARSE_ATTN_BACKEND", "sdpa")


def _package(name, path):
    if name not in sys.modules:
        module = types.ModuleType(name)
        module.__path__ = [path]
        sys.modules[name] = module


def trellis2(module):
    """A submodule of trellis2, for example ``models.sparse_structure_flow``."""
    if not os.path.isdir(TRELLIS2):
        raise FileNotFoundError(f"Clone microsoft/TRELLIS.2 at {TRELLIS2_COMMIT} into {TRELLIS2}.")
    _package("trellis2", os.path.join(TRELLIS2, "trellis2"))
    return importlib.import_module("trellis2." + module)


def blip3d(module):
    """A submodule of blip3d, for example ``cond.connector``."""
    if not os.path.isdir(BLIP3D):
        raise FileNotFoundError(f"Clone SalesforceAIResearch/BLIP-3D at {BLIP3D_COMMIT} into {BLIP3D}.")
    _package("blip3d", os.path.join(BLIP3D, "blip3d"))
    return importlib.import_module("blip3d." + module)
