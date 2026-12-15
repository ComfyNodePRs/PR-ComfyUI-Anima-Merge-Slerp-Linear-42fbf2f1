"""The weights as they are in the file a model was loaded from.

ComfyUI can convert weights while loading them (to the type the GPU prefers, to
fp8, ...), so a loaded model may be less precise than its file. A tensor of the
file is used only if converting it to the loaded type reproduces the loaded
tensor bit for bit. Otherwise the loaded tensor is used, and reported.
"""

import os

import torch
from safetensors import SafetensorError, safe_open

# every Anima / Predict 2 file has this weight once; what precedes it is the key prefix
ANCHOR = "x_embedder.proj.1.weight"


def stamp(path):
    """Size and modification time, or None if there is no such file."""
    try:
        status = os.stat(path)
    except (OSError, TypeError):
        return None
    return status.st_size, status.st_mtime_ns


def same_bits(first, second):
    """Equal shape, type and bytes (NaN equals the same NaN, -0 differs from 0)."""
    if first.shape != second.shape or first.dtype != second.dtype:
        return False
    return torch.equal(
        first.contiguous().reshape(-1).view(torch.uint8),
        second.contiguous().reshape(-1).view(torch.uint8),
    )


class SourceFile:
    """Read access to the safetensors file behind a model (memory mapped)."""

    def __init__(self, path):
        self.path = path
        self.stamp = stamp(path)
        self._handle = None
        self._prefix = ""
        if self.stamp is None or not path.lower().endswith((".safetensors", ".sft")):
            return
        try:
            handle = safe_open(path, framework="pt", device="cpu")
            anchors = [name for name in handle.keys() if name.endswith(ANCHOR)]  # noqa: SIM118
        except (OSError, SafetensorError):
            return
        if anchors:
            self._handle = handle
            self._prefix = min(anchors, key=len)[: -len(ANCHOR)]

    @property
    def readable(self):
        return self._handle is not None

    def unchanged(self):
        return stamp(self.path) == self.stamp

    def original(self, name, loaded):
        """The tensor to merge from for the loaded tensor ``name``.

        ``loaded`` itself if the file holds the same bytes, the file's (more
        precise) tensor if converting it gives ``loaded``, otherwise None.
        """
        if self._handle is None:
            return None
        try:
            tensor = self._handle.get_tensor(self._prefix + name)
        except (OSError, SafetensorError):
            return None
        if tensor.shape != loaded.shape:
            return None
        if tensor.dtype == loaded.dtype:
            return loaded if same_bits(tensor, loaded) else None
        return tensor if same_bits(tensor.to(loaded.dtype), loaded) else None
