"""Weights as linear combinations of source tensors.

A merged weight is remembered as ``((coefficient, source), ...)``. It can be
evaluated at any time in float64 from the original weights and rounded exactly
once, however many merges produced it.
"""

import torch

import comfy.lora
from comfy.model_patcher import get_key_weight
from comfy.weight_adapter import WeightAdapterBase

from .native import core

try:
    from comfy.quant_ops import QuantizedTensor
except ImportError:  # pragma: no cover - ComfyUI without quantization support
    QuantizedTensor = ()

DTYPE_NAMES = {
    torch.float64: "f64",
    torch.float32: "f32",
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "e4m3fn",
    torch.float8_e5m2: "e5m2",
}


def is_quantized(tensor):
    return bool(QuantizedTensor) and isinstance(tensor, QuantizedTensor)


def on_cpu(tensor):
    return tensor if tensor.device.type == "cpu" else tensor.to("cpu")


def as_buffer(tensor):
    """The tensor's memory as bytes, without copying when it is already usable."""
    tensor = tensor.detach()
    if not tensor.is_contiguous() or (tensor.numel() and tensor.data_ptr() % tensor.element_size()):
        tensor = tensor.clone(memory_format=torch.contiguous_format)
    return tensor.reshape(-1).view(torch.uint8).numpy()


class Raw:
    """A tensor exactly as the model holds it."""

    def __init__(self, tensor):
        self.tensor = tensor
        self.ident = ("raw", id(tensor))

    def load(self):
        tensor = on_cpu(self.tensor)
        if tensor.dtype not in DTYPE_NAMES:
            tensor = tensor.to(torch.float64)
        return tensor


class Dequantized:
    """A weight that its layer has to convert back to floating point."""

    def __init__(self, tensor, convert):
        self.tensor = tensor
        self.convert = convert
        self.ident = ("dequantized", id(tensor))

    def load(self):
        # the same steps ComfyUI's own patching performs
        value = on_cpu(self.tensor).to(torch.float32, copy=True)
        value = self.convert(value, inplace=True)
        return value if value.dtype in DTYPE_NAMES else value.to(torch.float32)


class Patched:
    """Another node changed the weight (LoRA etc.); those patches are applied in float64."""

    def __init__(self, base, patches, key):
        self.base = base
        self.patches = list(patches)
        self.key = key
        self.ident = ("patched", id(self))

    def load(self):
        value = materialize(self.base, torch.float64)[0]
        return comfy.lora.calculate_weight(self.patches, value, self.key, intermediate_dtype=torch.float64)


def source(patcher, key):
    """``(raw weight, leaf)`` of the unpatched weight ``key``."""
    weight, _, convert = get_key_weight(patcher.model, key)
    backup = patcher.backup.get(key)
    if backup is not None:
        weight = backup.weight
    hook_backup = patcher.hook_backup.get(key)
    if hook_backup is not None:
        weight = hook_backup[0]

    if is_quantized(weight):
        return weight, Dequantized(weight, convert or (lambda value, **_: value.dequantize()))
    if convert is not None and convert(weight, inplace=False) is not weight:
        return weight, Dequantized(weight, convert)
    return weight, Raw(weight)


def specs(terms):
    """The terms in the form the Rust core takes."""
    result = []
    for coefficient, leaf in terms:
        value = leaf.load()
        result.append((coefficient, as_buffer(value), DTYPE_NAMES[value.dtype]))
    return result


def combine(first, second, c1, c2):
    """``c1 * first + c2 * second`` as one list of terms with each source once."""
    totals = {}
    for scale, terms in ((c1, first), (c2, second)):
        for coefficient, leaf in terms:
            previous = totals.get(leaf.ident, (0.0, leaf))[0]
            totals[leaf.ident] = (previous + scale * coefficient, leaf)
    # a zero coefficient must disappear: 0 * Inf would be NaN
    return tuple(term for term in totals.values() if term[0] != 0.0)


def shape_of(terms):
    leaf = terms[0][1]
    while isinstance(leaf, Patched):
        leaf = leaf.base[0][1]
    return leaf.tensor.shape


def materialize(terms, dtype):
    """``(tensor, nan, inf, saturated)`` of the terms rounded once to ``dtype``."""
    out = torch.empty(shape_of(terms), dtype=dtype)
    nan, inf, saturated = core().evaluate_into(as_buffer(out), DTYPE_NAMES[dtype], specs(terms))
    return out, nan, inf, saturated


class MergedWeight(WeightAdapterBase):
    """The ComfyUI patch that stands for a merged weight.

    Nothing is computed until ComfyUI needs the weight (sampling, or a core
    save node). It is then built in model1's type and kept, so that low-VRAM
    patching does not rebuild it at every step. Merges that are only chained or
    saved with this package never build it.
    """

    name = "anima_merge"

    def __init__(self, terms, dtype):
        self.terms = terms
        self.dtype = dtype
        self.weights = ()
        self.loaded_keys = set()
        self._value = None

    def value(self):
        if self._value is None:
            coefficient, leaf = self.terms[0]
            if len(self.terms) == 1 and coefficient == 1.0 and isinstance(leaf, Raw) and leaf.tensor.dtype == self.dtype:
                self._value = on_cpu(leaf.tensor)
            else:
                self._value = materialize(self.terms, self.dtype)[0]
        return self._value

    def calculate_weight(self, weight, key, strength, strength_model, offset, function,
                         intermediate_dtype=torch.float32, original_weight=None):
        weight.copy_(self.value())
        return weight
