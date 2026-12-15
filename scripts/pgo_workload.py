"""Representative work for profile-guided optimisation (PGO and BOLT).

Usage: python pgo_workload.py <path of the extension module>
Standard library only: it runs inside the build containers.
"""

import importlib.machinery
import importlib.util
import random
import struct
import sys

SIZE = {"f64": 8, "f32": 4, "f16": 2, "bf16": 2, "e4m3fn": 1, "e5m2": 1}
ELEMENTS = 1 << 20


def load(path):
    name = "_anima_merge_core"
    loader = importlib.machinery.ExtensionFileLoader(name, path)
    spec = importlib.util.spec_from_file_location(name, path, loader=loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def weights(core, seed, dtype):
    """Values distributed like network weights, in ``dtype``."""
    rng = random.Random(seed)
    block = [rng.gauss(0, 0.02) for _ in range(1 << 14)]
    wide = bytearray(struct.pack(f"<{len(block)}d", *block) * (ELEMENTS // len(block)))
    out = bytearray(ELEMENTS * SIZE[dtype])
    core.evaluate_into(out, dtype, [(1.0, wide, "f64")])
    return out


def main(path):
    core = load(path)
    # (source types, output type, repetitions): bf16 is what Anima is distributed in
    plans = [
        (("bf16", "bf16"), "bf16", 12),
        (("f32", "f32"), "f32", 3),
        (("bf16", "f32"), "bf16", 3),
        (("f16", "f16"), "f16", 3),
        (("bf16", "bf16"), "f32", 2),
        (("bf16", "bf16"), "f64", 1),
        (("e4m3fn", "e4m3fn"), "bf16", 1),
        (("e5m2", "bf16"), "f16", 1),
        (("f64", "f64"), "f64", 1),
    ]
    for (type1, type2), target, repetitions in plans:
        a, b = weights(core, 1, type1), weights(core, 2, type2)
        out = bytearray(ELEMENTS * SIZE[target])
        for index in range(repetitions):
            for mode in ("slerp", "linear"):
                result = core.plan_merge(
                    [(1.0, a, type1)], [(1.0, b, type2)], 0.3 + index % 3 * 0.2, mode, True, target
                )
                core.evaluate_into(out, target, [(result[1], a, type1), (result[2], b, type2)])
        core.non_finite([(1.0, a, type1)])
        core.evaluate_into(out, target, [(1.0, a, type1)])
    # many small tensors, as in a real model
    a, b = weights(core, 3, "bf16"), weights(core, 4, "bf16")
    out = bytearray(2 * 4096)
    for index in range(600):
        start = 2 * 4096 * (index % 100)
        x, y = a[start : start + 2 * 4096], b[start : start + 2 * 4096]
        result = core.plan_merge([(1.0, x, "bf16")], [(1.0, y, "bf16")], 0.5, "slerp", True, "bf16")
        core.evaluate_into(out, "bf16", [(result[1], x, "bf16"), (result[2], y, "bf16")])


if __name__ == "__main__":
    main(sys.argv[1])
