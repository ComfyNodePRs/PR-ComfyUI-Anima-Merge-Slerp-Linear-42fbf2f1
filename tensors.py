"""Weights as linear combinations of source tensors.

A merged weight is remembered as ``((coefficient, source), ...)``. It can be
evaluated at any time in float64 from the original weights and rounded exactly
once, however many merges produced it.
"""

import hashlib
import os

import comfy.lora
import torch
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
    """A floating point tensor of one source model.

    ``memory`` is what the model holds. ``original`` is the more precise tensor
    of its file, when ComfyUI converted the weight while loading it.
    """

    def __init__(self, memory):
        self.memory = memory
        self.original = None
        self.file = None
        self.label = None
        self.unverified = None  # name of the source, when its file could not be used
        self.ident = ("raw", id(memory))

    @property
    def tensor(self):
        if self.original is None:
            return self.memory
        if self.file.unchanged():
            return self.original
        self.unverified = self.label
        return self.memory

    def load(self):
        tensor = on_cpu(self.tensor)
        if tensor.dtype not in DTYPE_NAMES:
            tensor = tensor.to(torch.float64)
        return tensor


def exact_dequantize(tensor):
    """``values * scale`` in float64 for quantized layouts that are a plain product, else None."""
    values = getattr(tensor, "_qdata", None)
    scale = getattr(getattr(tensor, "_params", None), "scale", None)
    if values is None or scale is None:
        return None
    try:
        return on_cpu(values).to(torch.float64) * on_cpu(scale).to(torch.float64)
    except (RuntimeError, TypeError):
        return None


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
        # ComfyUI multiplies in float32; redo it in float64 if that is all the layout does
        exact = exact_dequantize(self.tensor)
        if (
            exact is not None
            and exact.shape == value.shape
            and torch.equal(exact.to(torch.float32).to(value.dtype), value)
        ):
            return exact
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


def source(patcher, key, file=None, label=None):
    """``(raw weight, leaf)`` of the unpatched weight ``key``.

    With ``label`` set, the weight is matched against ``file`` (see originals.py).
    """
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
    leaf = Raw(weight)
    if label is not None and weight.is_floating_point():
        loaded = on_cpu(weight.detach())
        original = None if file is None else file.original(key.removeprefix("diffusion_model."), loaded)
        leaf.label = label
        if original is None:
            leaf.unverified = label
        elif original is not loaded:
            leaf.original, leaf.file = original, file
    return weight, leaf


def unverified(terms):
    """For each weight in ``terms`` that could not be matched to its file, the source's name."""
    for _, leaf in terms:
        if isinstance(leaf, Patched):
            yield from unverified(leaf.base)
        elif isinstance(leaf, Raw):
            leaf.tensor  # noqa: B018 - notices a file that changed since it was matched
            if leaf.unverified:
                yield leaf.unverified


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

    def __init__(self, terms, dtype, linear=None):
        self.terms = terms
        self.dtype = dtype
        self.linear = linear  # the linear merge of the same inputs, if ``terms`` is a Slerp
        self.weights = ()
        self.loaded_keys = set()
        self._value = None

    def value(self):
        if self._value is None:
            coefficient, leaf = self.terms[0]
            if (
                len(self.terms) == 1
                and coefficient == 1.0
                and isinstance(leaf, Raw)
                and leaf.tensor.dtype == self.dtype
            ):
                self._value = on_cpu(leaf.tensor)
            else:
                self._value = materialize(self.terms, self.dtype)[0]
        return self._value

    def calculate_weight(
        self,
        weight,
        key,
        strength,
        strength_model,
        offset,
        function,
        intermediate_dtype=torch.float32,
        original_weight=None,
    ):
        # float64 is asked for by our own saving (another node merged this model):
        # answer with the exact value, not with the rounded in-memory one
        value = materialize(self.terms, torch.float64)[0] if weight.dtype == torch.float64 else self.value()
        dtype = weight.dtype
        if value.dtype not in (torch.float8_e4m3fn, torch.float8_e5m2):
            # never hand a result on in less precision than it has (ComfyUI may compute in fp16)
            dtype = torch.promote_types(dtype, value.dtype)
        return value.to(weight.device, dtype, copy=True)


def digest(changes):
    """A hash of the patches in ``changes``: the same LoRA gives the same value."""
    result = hashlib.sha256()

    def feed(item):
        if isinstance(item, MergedWeight):
            feed(item.terms)
        elif isinstance(item, Patched):
            feed(item.base)
            feed(item.patches)
        elif isinstance(item, (Raw, Dequantized)):
            feed(item.tensor)
        elif isinstance(item, torch.Tensor):
            value = on_cpu(item.dequantize() if is_quantized(item) else item.detach())
            result.update(f"T{value.dtype}{tuple(value.shape)}".encode())
            result.update(as_buffer(value))
        elif isinstance(item, WeightAdapterBase):
            feed(type(item).__name__)
            feed(item.weights)
        elif isinstance(item, (list, tuple)):
            result.update(b"[")
            for element in item:
                feed(element)
            result.update(b"]")
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                feed(str(key))
                feed(item[key])
        elif item is None or isinstance(item, (bool, int, float, str)):
            result.update(f"{item!r};".encode())
        elif callable(item):
            result.update(getattr(item, "__qualname__", type(item).__name__).encode())
        else:
            result.update(os.urandom(16))  # unknown content is never treated as identical

    feed(changes)
    return result.hexdigest()
