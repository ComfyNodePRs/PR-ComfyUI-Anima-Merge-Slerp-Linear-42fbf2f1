"""The nodes inside a real ComfyUI, with small models of the real Anima class.

Set COMFYUI_PATH to a ComfyUI checkout; these tests are skipped without it.
"""

import gc
import importlib.util
import json
import math
import os
import struct
import sys
import threading
import time

import pytest

COMFYUI = os.environ.get("COMFYUI_PATH")
if not COMFYUI:
    pytest.skip("COMFYUI_PATH is not set", allow_module_level=True)
sys.path.insert(0, COMFYUI)

from comfy.cli_args import args  # noqa: E402

args.cpu = True

import comfy.lora  # noqa: E402
import comfy.model_patcher  # noqa: E402
import comfy.ops  # noqa: E402
import psutil  # noqa: E402
import torch  # noqa: E402
from comfy.ldm.anima.model import Anima, LLMAdapter  # noqa: E402
from comfy.ldm.cosmos.predict2 import MiniTrainDIT  # noqa: E402
from safetensors.torch import load_file, save_file  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location(
    "anima_merge", os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT]
)
package = importlib.util.module_from_spec(spec)
sys.modules["anima_merge"] = package
spec.loader.exec_module(package)
nodes = sys.modules["anima_merge.nodes"]
history = sys.modules["anima_merge.history"]

CPU = torch.device("cpu")
MERGE = nodes.ModelMergeAnima()
PREFIX = "diffusion_model."


# ---------------------------------------------------------------- test models


class Wrapper(torch.nn.Module):
    def __init__(self, dit):
        super().__init__()
        self.diffusion_model = dit

    def state_dict_for_saving(self, unet_state_dict, **kwargs):  # what BaseModel does for Anima
        return {"model.diffusion_model." + key: value for key, value in unet_state_dict.items()}


def architecture(
    anima=True,
    blocks=28,
    adapter_layers=2,
    in_channels=16,
    channels=96,
    device="cpu",
    operations=comfy.ops.manual_cast,
    dtype=torch.float32,
):
    cls = Anima if anima else MiniTrainDIT
    dit = cls.__new__(cls)
    MiniTrainDIT.__init__(
        dit,
        max_img_h=240,
        max_img_w=240,
        max_frames=128,
        in_channels=in_channels,
        out_channels=16,
        patch_spatial=2,
        patch_temporal=1,
        concat_padding_mask=True,
        model_channels=channels,
        num_blocks=blocks,
        num_heads=4,
        crossattn_emb_channels=32,
        pos_emb_cls="rope3d",
        pos_emb_learnable=True,
        use_adaln_lora=True,
        adaln_lora_dim=16,
        device=device,
        dtype=dtype,
        operations=operations,
    )
    if anima:
        dit.llm_adapter = LLMAdapter(
            source_dim=32,
            target_dim=32,
            model_dim=32,
            num_layers=adapter_layers,
            num_heads=4,
            device=device,
            dtype=dtype,
            operations=operations,
        )
    return dit


LIMITS = {
    torch.float32: (torch.finfo(torch.float32).max, 2.0**-149),
    torch.float16: (65504.0, 2.0**-24),
    torch.bfloat16: (torch.finfo(torch.bfloat16).max, 2.0**-133),
    torch.float8_e4m3fn: (448.0, 2.0**-9),
}
# magnitudes that round to infinity: the largest value plus half a step
OVERFLOW = {
    torch.float32: (2 - 2.0**-24) * 2.0**127,
    torch.float16: 65520.0,
    torch.bfloat16: (2 - 2.0**-8) * 2.0**127,
    torch.float8_e4m3fn: 464.0,
}
PATTERNS = ["random", "maximum", "tiny", "zeros", "mixed", "nonfinite"]


def fill(shape, dtype, pattern, generator):
    largest, smallest = LIMITS[dtype]
    n = math.prod(shape)
    noise = torch.randn(n, generator=generator, dtype=torch.float64) * 0.02
    sign = torch.where(torch.rand(n, generator=generator) < 0.5, -1.0, 1.0).double()
    if pattern == "random":
        value = noise
    elif pattern == "maximum":
        value = sign * largest
    elif pattern == "tiny":
        value = sign * smallest * torch.randint(1, 4, (n,), generator=generator)
    elif pattern == "zeros":
        value = torch.zeros(n, dtype=torch.float64)
    elif pattern == "mixed":
        choices = torch.stack([sign * largest, sign * smallest, noise, torch.zeros(n, dtype=torch.float64), sign])
        value = choices.gather(0, torch.randint(0, 5, (1, n), generator=generator))[0]
    else:  # nonfinite
        value = noise.clone()
        value[0::7] = float("nan")
        if dtype != torch.float8_e4m3fn:
            value[1::11] = float("inf")
            value[2::13] = float("-inf")
    return value.reshape(shape).to(dtype)


def state_for(dtype=torch.float32, pattern="random", seed=0, **layout):
    generator = torch.Generator().manual_seed(seed)
    dit = architecture(device="meta", **layout)
    return {k: fill(v.shape, dtype, pattern, generator) for k, v in dit.state_dict().items()}


def patcher_for(state, **layout):
    dit = architecture(device="cpu", **layout)  # real buffers, so that the model can be moved
    for key, value in state.items():
        module_name, _, name = key.rpartition(".")
        module = dit.get_submodule(module_name)
        if name in module._parameters:
            module._parameters[name] = torch.nn.Parameter(value, requires_grad=False)
        else:
            module._buffers[name] = value
    return comfy.model_patcher.ModelPatcher(Wrapper(dit), load_device=CPU, offload_device=CPU)


def model(dtype=torch.float32, pattern="random", seed=0, **layout):
    return patcher_for(state_for(dtype, pattern, seed, **layout), **layout)


def load(path, **layout):
    """Like a ComfyUI loader node: a patcher that remembers its file."""
    state = {k.removeprefix("model.diffusion_model."): v.clone() for k, v in load_file(path).items()}
    patcher = patcher_for(state, **layout)
    patcher.cached_patcher_init = (load, (str(path), {}))
    return patcher


def on_disk(folder, name, **options):
    path = os.path.join(folder, name)
    save_file({"model.diffusion_model." + k: v.contiguous() for k, v in state_for(**options).items()}, path)
    return load(path)


def merge(model1, model2, ratio=0.5, mode="slerp", **ratios):
    return MERGE.merge(model1, model2, mode, **{**dict.fromkeys(nodes.GROUPS, ratio), **ratios})[0]


def weights(patcher):
    """The weights a sampler would use."""
    out = {}
    for key, entry in patcher.get_key_patches(PREFIX).items():
        (weight, _), patches = entry[0], entry[1:]
        if patches:
            weight = comfy.lora.calculate_weight(patches, weight.clone(), key, intermediate_dtype=weight.dtype)
        out[key] = weight
    return out


def save(patcher, output, dtype="BF16", record=True, prompt=None):
    before = set(output.rglob("*.safetensors"))
    nodes.ModelMergeAnimaSave().save(patcher, "diffusion_models/anima_merge", dtype, record, prompt, None)
    (path,) = set(output.rglob("*.safetensors")) - before
    assert not list(output.rglob("*.partial"))
    return path


def header_of(path):
    with open(path, "rb") as file:
        (length,) = struct.unpack("<Q", file.read(8))
        return json.loads(file.read(length))


def saved_weights(path):
    return {PREFIX + k.removeprefix("model.diffusion_model."): v for k, v in load_file(path).items()}


# ------------------------------------------------- an independent reference


def reference(a, b, ratio, mode, dtype):
    """What the merge should produce, computed with torch in float64."""
    a, b = a.double(), b.double()
    if ratio == 1.0:
        return a
    if ratio == 0.0:
        return b
    linear = ratio * a + (1 - ratio) * b
    if mode == "linear" or a.dim() < 2 or a.numel() < 64 or not (a.isfinite().all() and b.isfinite().all()):
        return linear
    norm_a, norm_b = torch.linalg.vector_norm(a), torch.linalg.vector_norm(b)
    if norm_a < 1e-6 or norm_b < 1e-6:
        return linear
    cos = torch.dot(a.flatten() / norm_a, b.flatten() / norm_b).clamp(-1, 1)
    if cos.abs() > 0.9995:
        return linear
    theta = torch.acos(cos)
    mixed = (torch.sin(ratio * theta) * (a / norm_a) + torch.sin((1 - ratio) * theta) * (b / norm_b)) / torch.sin(theta)
    result = mixed * (ratio * norm_a + (1 - ratio) * norm_b)
    return linear if result.abs().max() >= OVERFLOW.get(dtype, math.inf) else result


def assert_close(got, want, dtype, name):
    """Equal within one unit in the last place of ``dtype``; same NaN and Inf."""
    info = torch.finfo(dtype)
    got = got.double()
    want = torch.where(want.isfinite(), want.clamp(-info.max, info.max), want)
    assert torch.equal(got.isnan(), want.isnan()), name
    assert torch.equal(got.isinf(), want.isinf()), name
    finite = want.isfinite()
    scale = float(want[finite].abs().max()) if finite.any() else 0.0
    # the last term is the accuracy of the reference itself (matters where the terms cancel)
    allowed = want[finite].abs() * info.eps + info.smallest_normal * info.eps + scale * 1e-12
    assert bool((torch.abs(got[finite] - want[finite]) <= allowed).all()), name


def check_merge(first, second, ratio, mode, merged):
    originals1, originals2 = weights(first), weights(second)
    for key, got in weights(merged).items():
        dtype = originals1[key].dtype
        assert got.dtype == dtype and got.shape == originals1[key].shape
        want = reference(originals1[key], originals2[key], ratio, mode, dtype)
        assert_close(got, want, dtype, f"{key} {mode} {ratio}")


# ------------------------------------------------------------------- merging


def test_node_definition():
    inputs = nodes.ModelMergeAnima.INPUT_TYPES()["required"]
    assert list(inputs)[:3] == ["model1", "model2", "merge_mode"]
    assert "llm_adapter." in inputs and "pos_embedder." not in inputs
    assert inputs["blocks.27."][1]["default"] == 1.0
    saving = nodes.ModelMergeAnimaSave.INPUT_TYPES()["required"]
    assert saving["save_dtype"][0] == ["FP64", "FP32", "BF16", "FP16"]
    assert saving["save_dtype"][1]["default"] == "BF16"
    assert saving["record_metadata"][1]["default"] is True
    assert set(package.NODE_CLASS_MAPPINGS) == {"ModelMergeAnima", "ModelMergeAnimaSave"}
    assert package.NODE_DISPLAY_NAME_MAPPINGS["ModelMergeAnimaSave"] == "Model Merge Anima Save"


@pytest.mark.parametrize("anima", [True, False])
def test_every_weight_of_the_full_size_models_has_a_slider(anima):
    cls = Anima if anima else MiniTrainDIT
    dit = cls.__new__(cls)
    MiniTrainDIT.__init__(
        dit,
        max_img_h=240,
        max_img_w=240,
        max_frames=128,
        in_channels=16,
        out_channels=16,
        patch_spatial=2,
        patch_temporal=1,
        concat_padding_mask=True,
        model_channels=2048,
        num_blocks=28,
        num_heads=16,
        crossattn_emb_channels=1024,
        pos_emb_cls="rope3d",
        pos_emb_learnable=True,
        use_adaln_lora=True,
        adaln_lora_dim=256,
        device="meta",
        dtype=torch.float32,
        operations=comfy.ops.manual_cast,
    )
    if anima:
        dit.llm_adapter = LLMAdapter(
            source_dim=1024,
            target_dim=1024,
            model_dim=1024,
            num_layers=6,
            num_heads=16,
            device="meta",
            dtype=torch.float32,
            operations=comfy.ops.manual_cast,
        )
    for key in dit.state_dict():
        assert any(key.startswith(group) for group in nodes.GROUPS), key


@pytest.mark.parametrize(
    "dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float8_e4m3fn], ids=["fp32", "bf16", "fp16", "fp8"]
)
@pytest.mark.parametrize("pattern1, pattern2", [(a, b) for a in PATTERNS for b in PATTERNS])
def test_extreme_values(dtype, pattern1, pattern2):
    narrow = {"channels": 48}
    first, second = model(dtype, pattern1, seed=1, **narrow), model(dtype, pattern2, seed=2, **narrow)
    for mode in ("slerp", "linear"):
        merged = merge(first, second, 0.3, mode)
        check_merge(first, second, 0.3, mode, merged)


@pytest.mark.parametrize("ratio", [0.0, 0.01, 0.5, 0.99, 1.0])
@pytest.mark.parametrize("mode", ["slerp", "linear"])
def test_ratios(mode, ratio):
    first, second = model(torch.bfloat16, seed=1), model(torch.bfloat16, seed=2)
    merged = merge(first, second, ratio, mode)
    check_merge(first, second, ratio, mode, merged)


def test_each_slider_controls_only_its_own_weights():
    first, second = model(seed=1), model(seed=2)
    originals1, originals2 = weights(first), weights(second)
    before = {k: v.clone() for k, v in originals1.items()}
    for group in nodes.GROUPS:
        merged = weights(merge(first, second, 1.0, "linear", **{group: 0.0}))
        for key, value in merged.items():
            source = originals2 if key.removeprefix(PREFIX).startswith(group) else originals1
            assert torch.equal(value, source[key]), (group, key)
    for key, value in weights(first).items():  # the inputs are untouched
        assert torch.equal(value, before[key])


@pytest.mark.parametrize("dtype2", [torch.float32, torch.float16, torch.float8_e4m3fn], ids=["fp32", "fp16", "fp8"])
def test_models_of_different_precision(dtype2):
    first, second = model(torch.bfloat16, seed=1), model(dtype2, seed=2)
    check_merge(first, second, 0.5, "slerp", merge(first, second))


def test_merging_while_the_models_are_loaded(output):
    first, second = model(torch.bfloat16, seed=1), model(torch.bfloat16, seed=2)
    original = {k: v.clone() for k, v in weights(first).items()}
    merged = merge(first, second)
    expected = saved_weights(save(merged, output, "FP32"))
    merged.patch_model(device_to=CPU)  # what sampling does: the shared module now holds merged weights
    try:
        for key, value in saved_weights(save(merged, output, "FP32")).items():
            assert torch.equal(value, expected[key]), key
        again = merge(first, second)
        for key, value in saved_weights(save(again, output, "FP32")).items():
            assert torch.equal(value, expected[key]), key
    finally:
        merged.unpatch_model(device_to=CPU)
    for key, value in weights(first).items():
        assert torch.equal(value, original[key]), key


@pytest.mark.parametrize(
    "layout",
    [
        {"anima": False},
        {"blocks": 27},
        {"blocks": 29},
        {"adapter_layers": 3},
        {"in_channels": 17},
        {"channels": 128},
    ],
    ids=["predict2", "27-blocks", "29-blocks", "adapter-layers", "in-channels", "width"],
)
def test_similar_but_incompatible_models_are_rejected(layout):
    for first, second in ((model(), model(**layout)), (model(**layout), model())):
        with pytest.raises(ValueError, match="cannot be merged"):
            merge(first, second)


def test_two_predict2_models_merge():
    first, second = model(seed=1, anima=False), model(seed=2, anima=False)
    check_merge(first, second, 0.4, "slerp", merge(first, second, 0.4))


def test_other_architectures_are_rejected():
    def other():
        net = torch.nn.Module()
        net.diffusion_model = torch.nn.Linear(16, 16)
        return comfy.model_patcher.ModelPatcher(net, load_device=CPU, offload_device=CPU)

    with pytest.raises(ValueError, match="cannot be merged"):
        merge(other(), other())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.01, 1.01])
def test_invalid_ratios_stop_with_an_error(value):
    with pytest.raises(ValueError, match="finite number between"):
        merge(model(), model(seed=2), **{"blocks.3.": value})


# -------------------------------------------------------------------- saving

SAVE = {"FP64": torch.float64, "FP32": torch.float32, "BF16": torch.bfloat16, "FP16": torch.float16}


@pytest.mark.parametrize("save_dtype", list(SAVE))
@pytest.mark.parametrize("mode", ["slerp", "linear"])
def test_save_types(output, mode, save_dtype):
    first, second = model(torch.bfloat16, seed=1), model(torch.float32, seed=2)
    saved = saved_weights(save(merge(first, second, 0.3, mode), output, save_dtype))
    originals1, originals2 = weights(first), weights(second)
    assert saved.keys() == originals1.keys()
    dtype = SAVE[save_dtype]
    for key, got in saved.items():
        assert got.dtype == dtype
        want = reference(originals1[key], originals2[key], 0.3, mode, dtype)
        if dtype == torch.float64:
            assert torch.allclose(got, want, rtol=1e-11, atol=1e-13), key
        else:
            assert_close(got, want, dtype, key)


@pytest.mark.parametrize("save_dtype", list(SAVE))
def test_saving_the_largest_values(output, save_dtype):
    first, second = model(torch.float32, "maximum", seed=1), model(torch.float32, "maximum", seed=2)
    path = save(merge(first, second), output, save_dtype)
    for key, value in saved_weights(path).items():
        assert value.isfinite().all(), key
    warnings = header_of(path)["__metadata__"].get("anima_merge.warnings", "")
    assert ("beyond the" in warnings) == (save_dtype in ("BF16", "FP16"))


def test_a_chain_of_merges_is_rounded_only_once(output):
    a, b, c, d = (model(torch.bfloat16, seed=s) for s in (1, 2, 3, 4))
    merged = merge(merge(merge(a, b, 0.3, "linear"), c, 0.7, "linear"), d, 0.55, "linear")
    saved = saved_weights(save(merged, output, "FP64"))
    originals = [weights(m) for m in (a, b, c, d)]
    for key, got in saved.items():
        x, y, z, w = (o[key].double() for o in originals)
        want = 0.55 * (0.7 * (0.3 * x + 0.7 * y) + 0.3 * z) + 0.45 * w
        # rounding any intermediate to bf16 would be wrong by about 1e-3
        assert torch.allclose(got, want, rtol=1e-12, atol=1e-16), key


def test_patches_added_after_merging_are_saved(output):
    first, second = model(seed=1), model(seed=2)
    merged = merge(first, second, 0.5, "linear")
    key = PREFIX + "blocks.0.self_attn.q_proj.weight"
    difference = torch.full_like(weights(first)[key], 0.25)
    patched = merged.clone()
    patched.add_patches({key: (difference,)}, 2.0)  # like a LoRA loaded after the merge
    path = save(patched, output, "FP64")
    want = 0.5 * weights(first)[key].double() + 0.5 * weights(second)[key].double() + 0.5
    assert torch.allclose(saved_weights(path)[key], want, rtol=1e-12, atol=1e-16)
    assert "1 tensors changed by other nodes" in header_of(path)["__metadata__"]["anima_merge.history"]


def test_quantized_models(output):
    def quantized(seed):
        state = state_for(seed=seed)
        operations = comfy.ops.mixed_precision_ops({}, torch.float32)
        for key in [k for k in state if k.endswith("q_proj.weight")]:
            module = key.removesuffix(".weight")
            scale = state[key].abs().max() / 448.0
            state[key] = (state[key] / scale).to(torch.float8_e4m3fn)
            state[module + ".weight_scale"] = scale
            state[module + ".comfy_quant"] = torch.tensor(list(b'{"format": "float8_e4m3fn"}'), dtype=torch.uint8)
        dit = architecture(device="cpu", operations=operations)
        dit.load_state_dict(state, strict=False)
        return comfy.model_patcher.ModelPatcher(Wrapper(dit), load_device=CPU, offload_device=CPU)

    first, second = quantized(1), quantized(2)
    merged = merge(first, second, 0.5, "linear")
    path = save(merged, output, "BF16")
    saved = load_file(path)
    assert set(saved) == {"model.diffusion_model." + k for k in state_for()}  # no quantization leftovers
    assert all(v.dtype == torch.bfloat16 and v.isfinite().all() for v in saved.values())
    key = "blocks.0.self_attn.q_proj.weight"
    module1 = first.model.diffusion_model.get_submodule(key.removesuffix(".weight"))
    module2 = second.model.diffusion_model.get_submodule(key.removesuffix(".weight"))
    want = 0.5 * module1.weight.dequantize().double() + 0.5 * module2.weight.dequantize().double()
    assert_close(saved["model.diffusion_model." + key], want, torch.bfloat16, key)


# ------------------------------------------------------------------- history


def record_of(path):
    return json.loads(header_of(path)["__metadata__"]["anima_merge.record"])


def test_history_survives_repeated_merging(output, tmp_path):
    a = on_disk(tmp_path, "base.safetensors", seed=1)
    b = on_disk(tmp_path, "style.safetensors", seed=2)
    c = on_disk(tmp_path, "character.safetensors", seed=3)
    first = save(merge(a, b, 0.5), output, "BF16")
    second = save(merge(load(first), c, 0.7, "linear"), output, "FP16")
    # two descendants of the same base: shared ancestors must appear once
    other = save(merge(a, c, 0.2), output, "FP32")
    third = save(merge(load(second), load(other), 0.5), output, "BF16")

    record = record_of(third)
    kinds = [node["type"] for node in record["nodes"].values()]
    assert (kinds.count("file"), kinds.count("merge"), kinds.count("save")) == (3, 4, 4)
    assert record["head"] in record["nodes"]
    for node in record["nodes"].values():
        for parent in (node.get(k) for k in ("of", "model1", "model2")):
            assert parent is None or parent in record["nodes"]
    text = header_of(third)["__metadata__"]["anima_merge.history"]
    for expected in (
        "base.safetensors",
        "style.safetensors",
        "character.safetensors",
        "slerp merge",
        "linear merge",
        "saved as FP16",
        "anima_merge_00002_.safetensors",
        "blocks 0-27 0.7",
    ):
        assert expected in text, expected
    assert len(text) < 6000


def test_renamed_files_and_rewritten_weights(output, tmp_path):
    a = on_disk(tmp_path, "a.safetensors", seed=1)
    b = on_disk(tmp_path, "b.safetensors", seed=2)
    saved = save(merge(a, b), output)
    renamed = tmp_path / "renamed.safetensors"
    renamed.write_bytes(saved.read_bytes())
    kinds = [n["type"] for n in record_of(save(load(str(renamed)), output))["nodes"].values()]
    assert kinds.count("edited") == 0
    tampered = bytearray(saved.read_bytes())
    tampered[-1] ^= 1
    renamed.write_bytes(bytes(tampered))
    kinds = [n["type"] for n in record_of(save(load(str(renamed)), output))["nodes"].values()]
    assert kinds.count("edited") == 1


def test_recording_can_be_switched_off(output, tmp_path):
    merged = merge(on_disk(tmp_path, "a.safetensors", seed=1), on_disk(tmp_path, "b.safetensors", seed=2))
    on = header_of(save(merged, output, record=True, prompt={"1": "workflow"}))["__metadata__"]
    off = header_of(save(merged, output, record=False, prompt={"1": "workflow"}))["__metadata__"]
    assert {"anima_merge.history", "anima_merge.record", "prompt"} <= set(on)
    assert off == {"format": "pt"}
    assert "anima_merge.warnings" not in on


@pytest.mark.parametrize("record", [True, False])
def test_nan_and_inf_are_merged_with_a_warning_in_the_file(output, record, caplog):
    merged = merge(model(pattern="nonfinite", seed=1), model(seed=2))
    assert "NaN" in caplog.text
    metadata = header_of(save(merged, output, record=record))["__metadata__"]
    assert metadata["anima_merge.warnings"].startswith("WARNING: this model contains NaN or Inf")
    assert ("anima_merge.history" in metadata) == record


def test_saving_an_unmerged_model_converts_it(output):
    original = model(torch.float32, seed=1)
    originals = weights(original)
    for key, value in saved_weights(save(original, output, "FP16")).items():
        assert torch.equal(value, originals[key].half())


def test_interrupting_leaves_no_partial_file(output):
    import comfy.model_management

    merged = merge(model(seed=1), model(seed=2))
    comfy.model_management.interrupt_current_processing()
    with pytest.raises(comfy.model_management.InterruptProcessingException):
        nodes.ModelMergeAnimaSave().save(merged, "diffusion_models/anima_merge", "BF16", True)
    assert not list(output.rglob("*.safetensors*"))


# -------------------------------------------------------------------- memory


class Peak:
    """Highest resident memory while the block runs, relative to its start."""

    def __enter__(self):
        gc.collect()
        process = psutil.Process()
        self.start = self.high = process.memory_info().rss
        self.stop = threading.Event()

        def sample():
            while not self.stop.is_set():
                self.high = max(self.high, process.memory_info().rss)
                time.sleep(0.002)

        self.thread = threading.Thread(target=sample)
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.growth = self.high - self.start


def test_merging_and_saving_do_not_accumulate_memory(output):
    """Merges only compute coefficients, however long the chain; saving streams."""
    big = {"channels": 384}
    first, second = model(torch.bfloat16, seed=1, **big), model(torch.bfloat16, seed=2, **big)
    one_model = sum(v.numel() * v.element_size() for v in weights(first).values())
    assert one_model > 100e6
    gc.collect()
    with Peak() as peak:
        chain = [merge(first, second)]
        for _ in range(8):
            chain.append(merge(chain[-1], second))  # ComfyUI keeps every node output
    assert peak.growth < 0.5 * one_model, f"grew {peak.growth / 1e6:.0f} MB, one model is {one_model / 1e6:.0f} MB"
    remembered = chain[-1].get_attachment("anima_merge").weights
    assert max(len(w.terms) for w in remembered.values()) == 2  # the two sources
    assert all(w._value is None for w in remembered.values())

    with Peak() as peak:
        path = save(chain[-1], output, "FP64")
    size = path.stat().st_size
    assert size > 3.5 * one_model
    assert peak.growth < 0.25 * size, f"saving grew {peak.growth / 1e6:.0f} MB for a {size / 1e6:.0f} MB file"


def test_sampling_builds_the_weights_that_saving_computes(output):
    first, second = model(torch.bfloat16, seed=1), model(torch.bfloat16, seed=2)
    merged = merge(first, second, 0.3)
    saved = saved_weights(save(merged, output, "BF16"))
    merged.patch_model(device_to=CPU)
    try:
        live = merged.model.state_dict()
        for key, value in saved.items():
            assert torch.equal(live[key], value), key
    finally:
        merged.unpatch_model(device_to=CPU)


def test_core_nodes_accept_the_merged_model():
    """ModelMergeSimple adds the merged patch of its second input on top."""
    from comfy_extras.nodes_model_merging import ModelMergeSimple

    a, b, c = model(seed=1), model(seed=2), model(seed=3)
    ours = merge(a, b, 0.5, "linear")
    result = weights(ModelMergeSimple().merge(c, ours, 0.5)[0])
    x, y, z = weights(a), weights(b), weights(c)
    for key, value in result.items():
        want = 0.5 * z[key].double() + 0.25 * (x[key].double() + y[key].double())
        assert torch.allclose(value.double(), want, rtol=1e-6, atol=1e-8), key


@pytest.mark.parametrize("name", ["Anima", "CosmosT2IPredict2"])
def test_with_comfyui_model_classes(output, name):
    """The real BaseModel classes decide the key names; ComfyUI's own save node is the reference."""
    import comfy.model_base
    import comfy.supported_models

    unet_config = {
        "image_model": "anima" if name == "Anima" else "cosmos_predict2",
        "max_img_h": 240,
        "max_img_w": 240,
        "max_frames": 128,
        "in_channels": 16,
        "out_channels": 16,
        "patch_spatial": 2,
        "patch_temporal": 1,
        "concat_padding_mask": True,
        "model_channels": 96,
        "num_blocks": 28,
        "num_heads": 4,
        "crossattn_emb_channels": 32,
        "pos_emb_cls": "rope3d",
        "pos_emb_learnable": True,
        "use_adaln_lora": True,
        "adaln_lora_dim": 16,
    }

    def build(seed):
        config = getattr(comfy.supported_models, name)(dict(unet_config))
        config.set_inference_dtype(torch.float32, None)
        base = config.get_model({})
        assert type(base).__name__ == {"Anima": "Anima", "CosmosT2IPredict2": "CosmosPredict2"}[name]
        generator = torch.Generator().manual_seed(seed)
        for parameter in base.diffusion_model.parameters():
            parameter.data = torch.randn(parameter.shape, generator=generator) * 0.02
        return comfy.model_patcher.ModelPatcher(base, load_device=CPU, offload_device=CPU)

    first, second = build(1), build(2)
    path = save(merge(first, second, 0.5, "linear"), output, "FP32")
    core_names = set(merge(first, second).state_dict_for_saving())
    saved = load_file(path)
    assert set(saved) == core_names
    assert all(key.startswith("model.diffusion_model.") for key in saved)
    key = "model.diffusion_model.blocks.0.self_attn.q_proj.weight"
    want = (
        0.5 * first.model.state_dict()[key.removeprefix("model.")]
        + 0.5 * second.model.state_dict()[key.removeprefix("model.")]
    )
    assert torch.allclose(saved[key], want, rtol=1e-6, atol=1e-9)
