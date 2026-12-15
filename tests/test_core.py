"""The compiled core on its own. Needs neither torch nor ComfyUI."""

import math
import os
import random
import struct
import subprocess
import sys
from fractions import Fraction

import pytest
from helpers_native import load_core

core = load_core()

# name -> (struct code, mantissa bits, smallest normal exponent, largest finite)
FORMATS = {
    "f64": ("d", 52, -1022, (2 - 2**-52) * 2.0**1023),
    "f32": ("f", 23, -126, (2 - 2**-23) * 2.0**127),
    "f16": ("e", 10, -14, 65504.0),
    "bf16": (None, 7, -126, (2 - 2**-7) * 2.0**127),
    "e4m3fn": (None, 3, -6, 448.0),
    "e5m2": (None, 2, -14, 57344.0),
}
SIZE = {"f64": 8, "f32": 4, "f16": 2, "bf16": 2, "e4m3fn": 1, "e5m2": 1}


def pack(values, dtype):
    if dtype == "bf16":  # only for values that bf16 holds exactly
        return bytearray(b"".join(struct.pack("<f", v)[2:] for v in values))
    return bytearray(struct.pack(f"<{len(values)}{FORMATS[dtype][0]}", *values))


def unpack(data, dtype):
    data = bytes(data)
    if dtype == "bf16":
        return [struct.unpack("<f", b"\0\0" + data[i : i + 2])[0] for i in range(0, len(data), 2)]
    if dtype in ("e4m3fn", "e5m2"):
        out = bytearray(len(data) * 8)
        core.evaluate_into(out, "f64", [(1.0, bytearray(data), dtype)])
        return unpack(out, "f64")
    return list(struct.unpack(f"<{len(data) // SIZE[dtype]}{FORMATS[dtype][0]}", data))


def nearest(value, dtype):
    """Reference rounding with exact rational arithmetic (ties to even, saturating)."""
    _, mantissa, min_exponent, largest = FORMATS[dtype]
    if value == 0:
        return value
    exact = Fraction(abs(value))
    exponent = max(math.frexp(abs(value))[1] - 1, min_exponent)
    step = Fraction(2) ** (exponent - mantissa)
    result = min(float(round(exact / step) * step), largest)
    return math.copysign(result, value)


def evaluate(terms, dtype, count):
    out = bytearray(count * SIZE[dtype])
    status = core.evaluate_into(out, dtype, terms)
    return unpack(out, dtype), status


def merge_buffers(a, b, ratio, mode, dtype, out_dtype, count, eligible=True):
    """plan + evaluate, the way the nodes use the two."""
    result = core.plan_merge([(1.0, a, dtype)], [(1.0, b, dtype)], ratio, mode, eligible, out_dtype)
    terms = [(c, buffer, dtype) for c, buffer in ((result[1], a), (result[2], b)) if c != 0.0]
    return evaluate(terms, out_dtype, count)[0], result


def merge(a, b, ratio, mode="slerp", dtype="f64", out_dtype=None):
    return merge_buffers(pack(a, dtype), pack(b, dtype), ratio, mode, dtype, out_dtype or dtype, len(a))


def interesting_values(seed, count):
    rng = random.Random(seed)
    values = []
    for _ in range(count):
        kind = rng.randrange(4)
        if kind == 0:
            values.append(rng.uniform(-2, 2))
        elif kind == 1:  # any magnitude, including subnormals and overflow
            values.append(math.copysign(rng.random() * 2.0 ** rng.randint(-160, 140), rng.random() - 0.5))
        else:  # exactly on, or one f64 step beside, a tie of a narrow format
            mantissa = rng.choice([10, 7, 23, 3, 2])
            value = (rng.randrange(1 << mantissa, 1 << (mantissa + 1)) + 0.5) * 2.0 ** rng.randint(-30, 30)
            if kind == 3:
                value = math.nextafter(value, rng.choice([0, math.inf]))
            values.append(math.copysign(value, rng.random() - 0.5))
    return values


@pytest.mark.parametrize("dtype", list(FORMATS))
def test_rounding_is_exact_and_saturating(dtype):
    values = interesting_values(1, 20000)
    got, (nan, inf, _) = evaluate([(1.0, pack(values, "f64"), "f64")], dtype, len(values))
    assert (nan, inf) == (0, 0)
    assert got == [nearest(v, dtype) for v in values]


@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16"])
@pytest.mark.parametrize("ratio", [0.0, 0.3, 0.5, 0.99, 1.0])
def test_linear_is_one_rounding_of_the_float64_sum(dtype, ratio):
    rng = random.Random(2)
    a = [nearest(rng.uniform(-3, 3), dtype) for _ in range(5000)]
    b = [nearest(rng.uniform(-3, 3), dtype) for _ in range(5000)]
    got, result = merge(a, b, ratio, "linear", dtype)
    assert got == [nearest(ratio * x + (1 - ratio) * y, dtype) for x, y in zip(a, b, strict=False)]
    assert result[1:3] == (ratio, 1 - ratio)


def slerp_reference(a, b, ratio):
    norm_a, norm_b = math.sqrt(math.fsum(x * x for x in a)), math.sqrt(math.fsum(y * y for y in b))
    theta = math.acos(math.fsum(x / norm_a * (y / norm_b) for x, y in zip(a, b, strict=False)))
    w1, w2 = math.sin(ratio * theta) / math.sin(theta), math.sin((1 - ratio) * theta) / math.sin(theta)
    norm = ratio * norm_a + (1 - ratio) * norm_b
    return [(w1 * x / norm_a + w2 * y / norm_b) * norm for x, y in zip(a, b, strict=False)]


@pytest.mark.parametrize("ratio", [0.01, 0.3, 0.5, 0.99])
@pytest.mark.parametrize("correlation", [0.9, 0.0, -0.9])
def test_slerp_matches_an_independent_implementation(ratio, correlation):
    rng = random.Random(3)
    a = [rng.gauss(0, 0.02) for _ in range(30000)]
    b = [correlation * x + math.sqrt(1 - correlation**2) * rng.gauss(0, 0.02) for x in a]
    got, result = merge(a, b, ratio)
    assert result[0] == "slerp"
    assert got == pytest.approx(slerp_reference(a, b, ratio), rel=1e-9, abs=1e-15)


@pytest.mark.parametrize("dtype", list(FORMATS))
def test_slerp_of_the_largest_values_stays_finite(dtype):
    largest = FORMATS[dtype][3]
    rng = random.Random(4)
    a = [rng.choice([-largest, largest]) for _ in range(4096)]
    b = [rng.choice([-largest, largest]) for _ in range(4096)]
    if dtype in ("e4m3fn", "e5m2"):
        raw_a, raw_b = bytearray(4096), bytearray(4096)
        core.evaluate_into(raw_a, dtype, [(1.0, pack(a, "f64"), "f64")])
        core.evaluate_into(raw_b, dtype, [(1.0, pack(b, "f64"), "f64")])
        got, _ = merge_buffers(raw_a, raw_b, 0.5, "slerp", dtype, dtype, 4096)
    else:
        got, result = merge(a, b, 0.5, "slerp", dtype)
        assert result[0] in ("slerp", "linear_overflow")
    assert all(math.isfinite(v) for v in got)


def test_slerp_between_hugely_different_magnitudes():
    rng = random.Random(5)
    a = [rng.gauss(0, 1) * 1e150 for _ in range(4096)]
    b = [rng.gauss(0, 1) * 1e-4 for _ in range(4096)]  # 1e154 times smaller, above MIN_NORM
    got, result = merge(a, b, 0.5)
    assert result[0] == "slerp"
    assert all(math.isfinite(v) for v in got)


@pytest.mark.parametrize(
    "a, b, method",
    [
        ([0.0] * 128, [0.02] * 128, "linear_zero_norm"),
        ([0.02] * 128, [0.02] * 128, "linear_parallel"),
        ([0.02] * 128, [-0.02] * 128, "linear_parallel"),
        ([0.02] * 63, [0.01] * 63, "linear_small"),
        ([math.nan] + [0.02] * 127, [0.01] * 128, "linear_non_finite"),
    ],
)
def test_slerp_fallbacks(a, b, method):
    _, result = merge(a, b, 0.5)
    assert result[0] == method


def test_non_finite_values_are_counted_and_kept():
    a = [math.nan, math.inf, -math.inf, 1.0] + [0.5] * 100
    b = [2.0, 2.0, 2.0, math.nan] + [0.5] * 100
    got, result = merge(a, b, 0.5, "linear", "f32")
    assert result[3:7] == (1, 2, 1, 0)
    assert math.isnan(got[0]) and got[1] == math.inf and got[2] == -math.inf and math.isnan(got[3])
    got, _ = merge(a, b, 0.0, "linear", "f32")
    assert got[:3] == [2.0, 2.0, 2.0]  # ratio 0 is a copy of model2, never 0 * Inf


@pytest.mark.parametrize("ratio", [math.nan, math.inf, -0.1, 1.1])
def test_invalid_ratios_are_rejected(ratio):
    with pytest.raises(ValueError):
        merge([0.1] * 100, [0.2] * 100, ratio)


def test_invalid_buffers_are_rejected():
    four = bytearray(16)
    with pytest.raises(ValueError):
        core.evaluate_into(bytearray(8), "f32", [(1.0, four, "f32")])  # wrong size
    with pytest.raises(ValueError):
        core.evaluate_into(four, "f32", [(1.0, four, "f32")])  # output overlaps input
    with pytest.raises(ValueError):
        core.evaluate_into(bytearray(16), "f32", [])
    with pytest.raises(ValueError):
        core.evaluate_into(bytearray(16), "int8", [(1.0, four, "f32")])
    with pytest.raises(ValueError):
        core.plan_merge([(1.0, four, "f32")], [(1.0, bytearray(8), "f32")], 0.5, "slerp", True, "f32")
    with pytest.raises((ValueError, BufferError, TypeError)):
        core.evaluate_into(bytes(16), "f32", [(1.0, four, "f32")])  # read-only output


@pytest.mark.parametrize("threads", ["2", "64"])
def test_large_tensors_on_many_threads_with_a_small_stack(threads):
    """Splitting recurses deeper with more cores; its frames must stay small.

    This crashed (stack overflow) on 16+ threads with the LLM adapter's embedding.
    """
    program = """
import sys
sys.path.insert(0, sys.argv[1])
from helpers_native import load_core
core = load_core()
n = 1 << 23
a, b, out = (bytearray(bits) * n for bits in (b"\\x80\\x3c", b"\\x00\\x3c", bytes(2)))
x, y = [(1.0, a, "bf16")], [(1.0, b, "bf16")]
for mode in ("slerp", "linear"):
    core.plan_merge(x, y, 0.5, mode, True, "bf16")
core.plan_merge([(0.5, a, "bf16"), (0.5, b, "bf16")], y, 0.5, "slerp", True, "bf16")
core.evaluate_into(out, "bf16", [(0.5, a, "bf16"), (0.5, b, "bf16")])
core.evaluate_into(out, "f16", [(1.0, a, "bf16")])
core.non_finite(x)
print("done")
"""
    environment = dict(os.environ, RAYON_NUM_THREADS=threads, RUST_MIN_STACK=str(512 * 1024))
    result = subprocess.run(
        [sys.executable, "-c", program, os.path.dirname(os.path.abspath(__file__))],
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.stdout.strip() == "done", f"exit code {result.returncode}: {result.stderr[-2000:]}"
