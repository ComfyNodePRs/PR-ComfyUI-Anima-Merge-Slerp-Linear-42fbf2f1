"""Precision through ComfyUI's own loader, which may convert weights while loading.

The loader is the real one; only model detection is replaced (small models) and,
on the CPU, the type a GPU would prefer is chosen by hand.
"""

import json
import logging
import os
import tomllib

import pytest

if not os.environ.get("COMFYUI_PATH"):
    pytest.skip("COMFYUI_PATH is not set", allow_module_level=True)

import torch
from safetensors.torch import load_file, save_file
from test_comfy import MERGE, ROOT, header_of, history, nodes, output, save  # noqa: F401

import comfy.model_detection
import comfy.model_management
import comfy.sd
import comfy.supported_models
import comfy.utils
import comfy.weight_adapter.lora
from comfy.ldm.anima import model as anima
from comfy_extras.nodes_model_merging import ModelMergeSimple

native = __import__("anima_merge.native", fromlist=["native"])
LAYER = "blocks.0.mlp.layer1.weight"
UNET = {
    "image_model": "anima", "max_img_h": 240, "max_img_w": 240, "max_frames": 128, "in_channels": 16,
    "out_channels": 16, "patch_spatial": 2, "patch_temporal": 1, "concat_padding_mask": True, "model_channels": 96,
    "num_blocks": 28, "num_heads": 4, "crossattn_emb_channels": 32, "pos_emb_cls": "rope3d",
    "pos_emb_learnable": True, "use_adaln_lora": True, "adaln_lora_dim": 16,
}  # fmt: skip


class SmallAdapter(anima.LLMAdapter):
    def __init__(self, **kwargs):
        super().__init__(source_dim=32, target_dim=32, model_dim=32, num_layers=2, num_heads=4, **kwargs)


def detect(state, prefix="", metadata=None):
    config = comfy.supported_models.Anima(dict(UNET))
    quantization = comfy.utils.detect_layer_quantization(state, prefix)
    if quantization:
        config.quant_config = quantization
    return config


@pytest.fixture(autouse=True)
def small_models(monkeypatch):
    monkeypatch.setattr(anima, "LLMAdapter", SmallAdapter)
    monkeypatch.setattr(comfy.model_detection, "model_config_from_unet", detect)


@pytest.fixture
def prefers(monkeypatch):
    """Make ComfyUI choose its types as it would on a GPU preferring ``dtype``."""

    def choose(dtype):
        if dtype:
            monkeypatch.setattr(comfy.model_management, "should_use_bf16", lambda *a, **k: dtype == "bf16")
            monkeypatch.setattr(comfy.model_management, "should_use_fp16", lambda *a, **k: dtype == "fp16")

    return choose


def state(seed, dtype=torch.float32):
    torch.manual_seed(seed)
    dit = anima.Anima(
        **{k: v for k, v in UNET.items() if k != "image_model"},
        device="meta",
        dtype=torch.float32,
        operations=torch.nn,
    )
    return {k: (torch.randn(v.shape, dtype=torch.float64) * 0.02).to(dtype) for k, v in dit.state_dict().items()}


def write(folder, name, tensors, metadata=None):
    path = os.path.join(folder, name + ".safetensors")
    save_file({"net." + k: v.contiguous() for k, v in tensors.items()}, path, metadata=metadata)
    return path


def load(path, **options):
    return comfy.sd.load_diffusion_model(path, model_options=options)


def merge(model1, model2, ratio=0.5, mode="linear"):
    return MERGE.merge(model1, model2, mode, **{g: ratio for g in nodes.GROUPS})[0]


def saved(path):
    return {k.removeprefix("model.diffusion_model."): v for k, v in load_file(path).items()}


def mean(a, b, dtype=torch.float64):
    return {k: (0.5 * a[k].double() + 0.5 * b[k].double()).to(dtype) for k in a}


def assert_equal(got, want):
    wrong = [k for k in want if not torch.equal(got[k], want[k])]
    assert not wrong, f"{len(wrong)} of {len(want)} tensors differ, e.g. {wrong[0]}"


def warnings_in(path):
    return header_of(path)["__metadata__"].get("anima_merge.warnings", "")


def record_types(path):
    record = json.loads(header_of(path)["__metadata__"]["anima_merge.record"])
    return [node["type"] for node in record["nodes"].values()]


@pytest.mark.parametrize("compute", [None, "bf16", "fp16"])
@pytest.mark.parametrize("stored", [torch.float64, torch.float32, torch.bfloat16, torch.float16], ids=str)
def test_saving_uses_the_files_precision(output, tmp_path, prefers, stored, compute):
    a, b = state(1, stored), state(2, stored)
    paths = write(tmp_path, "a", a), write(tmp_path, "b", b)
    prefers(compute)
    path = save(merge(*map(load, paths)), output, "FP64")
    assert_equal(saved(path), mean(a, b))
    assert not warnings_in(path)


def test_the_fp8_loader_option_does_not_reduce_the_saved_precision(output, tmp_path):
    a, b = state(1, torch.bfloat16), state(2, torch.bfloat16)
    paths = write(tmp_path, "a", a), write(tmp_path, "b", b)
    models = [load(path, dtype=torch.float8_e4m3fn) for path in paths]
    path = save(merge(*models), output, "FP64")
    assert_equal(saved(path), mean(a, b))
    assert not warnings_in(path)


def quantized(tensors, fmt):
    """ComfyUI's scaled quantization of the block weights, and their exact values."""
    stored, exact = {}, {}
    for key, value in tensors.items():
        if not (key.startswith("blocks.") and key.endswith(".weight") and value.dim() == 2):
            stored[key] = value
            continue
        if fmt == "int8_tensorwise":
            scale = (value.abs().max() / 127).float()
            packed = (value / scale).round().clamp(-127, 127).to(torch.int8)
        else:
            scale = (value.abs().max() / 448).float()
            packed = (value / scale).to(torch.float8_e4m3fn)
        module = key.removesuffix("weight")
        stored[key], stored[module + "weight_scale"] = packed, scale
        stored[module + "comfy_quant"] = torch.tensor(list(json.dumps({"format": fmt}).encode()), dtype=torch.uint8)
        exact[key] = packed.double() * scale.double()
    return stored, exact


@pytest.mark.parametrize("compute", [None, "bf16"])
@pytest.mark.parametrize("fmt", ["float8_e4m3fn", "int8_tensorwise"])
def test_quantized_files_are_dequantized_exactly(output, tmp_path, prefers, fmt, compute):
    (qa, a), (qb, b) = quantized(state(1), fmt), quantized(state(2), fmt)
    paths = write(tmp_path, "a", qa), write(tmp_path, "b", qb)
    prefers(compute)
    got = saved(save(merge(*map(load, paths)), output, "FP64"))
    assert_equal(got, mean(a, b))


@pytest.mark.parametrize("compute", [None, "bf16"])
def test_core_merge_of_a_merged_model_is_saved_exactly(output, tmp_path, prefers, compute):
    a, b, c = (state(seed, torch.bfloat16) for seed in (1, 2, 3))
    paths = [write(tmp_path, name, tensors) for name, tensors in zip("abc", (a, b, c), strict=True)]
    prefers(compute)
    outer = ModelMergeSimple().merge(load(paths[2]), merge(load(paths[0]), load(paths[1])), 0.5)[0]
    assert_equal(saved(save(outer, output, "FP64")), mean(c, mean(a, b)))


@pytest.mark.parametrize("compute_type", [torch.float16, torch.float32], ids=str)
def test_the_sampled_weight_is_not_cut_to_the_compute_type(tmp_path, monkeypatch, compute_type):
    a, b = state(1), state(2)
    merged = merge(load(write(tmp_path, "a", a)), load(write(tmp_path, "b", b)))
    monkeypatch.setattr(comfy.model_management, "lora_compute_dtype", lambda device: compute_type)
    got = merged.patch_weight_to_device("diffusion_model." + LAYER, return_weight=True)
    assert torch.equal(got, mean(a, b, torch.float32)[LAYER])


def test_weights_changed_in_memory_are_used_and_reported(output, tmp_path, caplog):
    a, b = state(1), state(2)
    first, second = load(write(tmp_path, "a", a)), load(write(tmp_path, "b", b))
    first.model.diffusion_model.blocks[0].mlp.layer1.weight.data.mul_(2)
    with caplog.at_level(logging.WARNING):
        merged = merge(first, second)
    assert "could not be matched" in caplog.text
    path = save(merged, output, "FP64")
    want = mean(a, b)
    want[LAYER] = (a[LAYER].double() + 0.5 * b[LAYER].double())
    assert_equal(saved(path), want)
    assert "1 weights could not be matched" in warnings_in(path) and "a.safetensors: 1" in warnings_in(path)
    assert sorted(record_types(path)) == ["file", "merge", "save", "unknown"]


def test_a_file_replaced_after_merging_is_not_read(output, tmp_path, prefers):
    a, b = state(1), state(2)
    paths = write(tmp_path, "a", a), write(tmp_path, "b", b)
    prefers("bf16")
    merged = merge(*map(load, paths))
    write(tmp_path, "new", state(3))
    os.replace(tmp_path / "new.safetensors", paths[0])
    path = save(merged, output, "FP64")
    in_memory = {k: v.to(torch.bfloat16) for k, v in a.items()}
    assert_equal(saved(path), mean(in_memory, b))
    assert "could not be matched" in warnings_in(path)


def lora(path, seed):
    model = load(path)
    torch.manual_seed(seed)
    value = model.model.diffusion_model.blocks[0].mlp.layer1.weight
    adapter = comfy.weight_adapter.lora.LoRAAdapter(
        set(), (torch.randn(value.shape[0], 2), torch.randn(2, value.shape[1]), 2.0, None, None, None)
    )
    model.add_patches({"diffusion_model." + LAYER: adapter}, 1.0)
    return model


def test_different_loras_get_different_history_ids(output, tmp_path):
    path = write(tmp_path, "a", state(1))

    def ids(model1, model2):
        saved_path = save(merge(model1, model2), output)
        record = json.loads(header_of(saved_path)["__metadata__"]["anima_merge.record"])
        (node,) = [n for n in record["nodes"].values() if n["type"] == "merge"]
        return node["model1"], node["model2"]

    first, second = ids(lora(path, 1), lora(path, 2))
    assert first != second
    assert ids(lora(path, 1), lora(path, 1)) == (first, first)


@pytest.mark.parametrize("node", ["text", {"type": 1}, {"type": "file", "files": 3}, {"type": "merge", "share": []}])
def test_a_damaged_history_is_ignored(output, tmp_path, node):
    damaged = json.dumps({"format": history.FORMAT, "head": "x", "nodes": {"x": node}})
    path = write(tmp_path, "a", state(1), {history.RECORD_KEY: damaged})
    assert record_types(save(load(path), output)) == ["file", "save"]


def test_a_slerp_that_does_not_fit_the_saved_type_is_saved_as_linear(output, tmp_path, caplog):
    a, b = state(1), state(2)
    value = torch.full_like(a[LAYER], 60000.0)
    a[LAYER] = value
    b[LAYER] = value.clone()
    b[LAYER][value.shape[0] // 2 :] *= -1  # orthogonal: Slerp reaches 84853 where both agree
    merged = merge(load(write(tmp_path, "a", a)), load(write(tmp_path, "b", b)), mode="slerp")
    with caplog.at_level(logging.WARNING):
        path = save(merged, output, "FP16")
    assert "saved the linear interpolation" in caplog.text
    assert torch.equal(saved(path)[LAYER], (0.5 * a[LAYER] + 0.5 * b[LAYER]).to(torch.float16))
    assert "beyond the" not in warnings_in(path)


def test_one_version_everywhere():
    for name in ("pyproject.toml", "rust/core/Cargo.toml", "rust/py/Cargo.toml"):
        with open(os.path.join(ROOT, name), "rb") as file:
            data = tomllib.load(file)
        assert data.get("project", data.get("package"))["version"] == native.VERSION, name
    assert native.core().__version__ == native.VERSION
