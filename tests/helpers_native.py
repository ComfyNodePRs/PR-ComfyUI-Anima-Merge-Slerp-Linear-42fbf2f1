"""Load native.py without importing ComfyUI."""

import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_core():
    spec = importlib.util.spec_from_file_location("anima_merge_native", os.path.join(ROOT, "native.py"))
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    return native.core()
