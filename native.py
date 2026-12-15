"""Load the Rust core that ships in ``bin/``."""

import importlib.machinery
import importlib.util
import os
import platform
import sys
import sysconfig
from functools import lru_cache

MODULE_NAME = "_anima_merge_core"
VERSION = "1.0.0"


def binary_path(root=None):
    """Path of the binary for the running interpreter (it may not exist)."""
    if sys.platform == "darwin":
        target, suffix = "macos-universal2", ".so"
    elif sys.platform == "win32":
        target = {"win-amd64": "windows-x86_64", "win-arm64": "windows-arm64"}.get(sysconfig.get_platform())
        suffix = ".pyd"
    elif sys.platform.startswith("linux"):
        target = {"x86_64": "linux-x86_64", "amd64": "linux-x86_64",
                  "aarch64": "linux-aarch64", "arm64": "linux-aarch64"}.get(platform.machine().lower())
        suffix = ".so"
    else:
        target, suffix = None, ""
    if target is None:
        raise ImportError(f"Anima Merge has no binary for this platform ({sys.platform}, {platform.machine()})")

    if sys.version_info < (3, 12):
        raise ImportError("Anima Merge needs Python 3.12 or newer")
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        if sys.version_info < (3, 15):
            raise ImportError("Anima Merge supports free-threaded Python from 3.15")
        flavor = "abi3t"
    else:
        flavor = "abi3"

    root = root or os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
    return os.path.join(root, target, f"{MODULE_NAME}.{flavor}{suffix}")


@lru_cache(maxsize=None)
def core():
    """The extension module. ``ANIMA_MERGE_CORE`` overrides the binary path."""
    path = os.environ.get("ANIMA_MERGE_CORE") or binary_path()
    if not os.path.isfile(path):
        raise ImportError(
            f"Anima Merge core binary not found: {path}\n"
            "Update the node to get the binaries, or build them with: python scripts/build_native.py"
        )
    loader = importlib.machinery.ExtensionFileLoader(MODULE_NAME, path)
    spec = importlib.util.spec_from_file_location(MODULE_NAME, path, loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    if module.__version__ != VERSION:
        raise ImportError(
            f"Anima Merge core binary is version {module.__version__}, the node is {VERSION}: {path}\n"
            "Update the node completely, or rebuild with: python scripts/build_native.py"
        )
    return module
