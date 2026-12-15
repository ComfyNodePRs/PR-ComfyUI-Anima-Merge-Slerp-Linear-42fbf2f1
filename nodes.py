"""ComfyUI nodes: merge Anima models (Slerp or linear) and save the result."""

import json
import logging
import math
import os
from collections import Counter

import comfy.model_management
import comfy.utils
import folder_paths
import torch
from comfy.cli_args import args

from . import history, originals, tensors, writer
from .native import core

PREFIX = "diffusion_model."
BLOCKS = 28
BASE_GROUPS = (
    ["x_embedder.", "t_embedder.", "t_embedding_norm."] + [f"blocks.{i}." for i in range(BLOCKS)] + ["final_layer."]
)
ADAPTER_GROUP = "llm_adapter."
GROUPS = [*BASE_GROUPS, ADAPTER_GROUP]
ATTACHMENT = "anima_merge"
QUANTIZATION_EXTRAS = (
    "comfy_quant",
    "weight_scale",
    "weight_scale_2",
    "input_scale",
    "pre_quant_scale",
    "weight_s_rel",
    "weight_s_channel",
    "scale_weight",
    "scale_input",
    "scaled_fp8",
)
SAVE_DTYPES = {"FP64": torch.float64, "FP32": torch.float32, "BF16": torch.bfloat16, "FP16": torch.float16}
TAG = "[Anima Merge]"


class Recipe:
    """What a merged model remembers: how to recompute each weight, and its history."""

    def __init__(self, weights, origin):
        self.weights = weights  # key -> the MergedWeight patch we added
        self.origin = origin  # history node


def quantization_extras(keys, weights):
    """Keys that only describe the quantization of another weight."""
    found = set()
    for key, weight in weights.items():
        if tensors.is_quantized(weight) or weight.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            module = key.rsplit(".", 1)[0]
            found.update(f"{module}.{name}" for name in QUANTIZATION_EXTRAS)
    return found & set(keys)


class Model:
    """The diffusion weights of a ComfyUI MODEL."""

    def __init__(self, patcher):
        self.patcher = patcher
        path = history.source_of(patcher).path
        file = originals.SourceFile(path) if path else None
        self.label = os.path.basename(path) if path else "a model that was not loaded from a file"
        self.file_readable = file is not None and file.readable
        self.recipe = patcher.get_attachment(ATTACHMENT)
        state = patcher.model_state_dict(filter_prefix=PREFIX)
        self.weights, self.leaves, self.buffers = {}, {}, {}
        for key in state:
            if key.endswith(tuple("." + name for name in QUANTIZATION_EXTRAS)):
                self.buffers[key] = state[key]
                continue
            try:
                weight, leaf = tensors.source(patcher, key, file, self.label)
            except AttributeError:
                self.buffers[key] = state[key]
                continue
            if weight.is_floating_point() or tensors.is_quantized(weight):
                self.weights[key], self.leaves[key] = weight, leaf
            else:
                self.buffers[key] = weight
        for key in quantization_extras(self.buffers, self.weights):
            del self.buffers[key]
        self.changes = {}  # key -> patches another node added

    def terms(self, key):
        """``key`` as it currently is, expressed in source tensors."""
        patches = self.patcher.patches.get(key, [])
        terms = ((1.0, self.leaves[key]),)
        merged = self.recipe.weights.get(key) if self.recipe else None
        if merged is not None:
            for index, patch in enumerate(patches):
                if patch[1] is merged:
                    terms, patches = merged.terms, patches[index + 1 :]
                    break
        if patches:
            self.changes[key] = patches
            return ((1.0, tensors.Patched(terms, patches, key)),)
        return terms

    def linear_fallback(self, key, terms):
        """The linear merge to use if the Slerp ``terms`` do not fit the saved type."""
        merged = self.recipe.weights.get(key) if self.recipe else None
        return merged.linear if merged is not None and terms is merged.terms else None

    def origin(self):
        if self.recipe:
            node = self.recipe.origin
        else:
            node = history.source_of(self.patcher)
            # a readable file whose weights are not the ones in memory is not this model
            node.differs = self.file_readable and any(
                getattr(leaf, "unverified", None) for leaf in self.leaves.values()
            )
        if not self.changes:
            return node
        changes = dict(self.changes)
        return history.Modified(node, len(changes), lambda: tensors.digest(changes))


def check_compatible(model1, model2):
    """Raise unless both models have the same Anima / Cosmos Predict 2 2B layout."""
    class1 = type(model1.patcher.model.diffusion_model)
    class2 = type(model2.patcher.model.diffusion_model)
    problems = []
    if class1 is not class2:
        problems.append(f"model classes differ: {class1.__name__} and {class2.__name__}")
    for label, model in (("model1", model1), ("model2", model2)):
        names = [key[len(PREFIX) :] for key in model.weights]
        missing = [group for group in BASE_GROUPS if not any(n.startswith(group) for n in names)]
        extra = any(n.startswith(f"blocks.{BLOCKS}.") for n in names)
        if missing or extra:
            problems.append(
                f"{label} is not an Anima or Cosmos Predict 2 2B model "
                f"({BLOCKS} blocks expected" + (f"; missing {missing[0]}" if missing else "; it has more") + ")"
            )
    if not problems:
        only1 = sorted(set(model1.weights) - set(model2.weights))
        only2 = sorted(set(model2.weights) - set(model1.weights))
        if only1:
            problems.append(f"{len(only1)} weights exist only in model1, e.g. {only1[0]}")
        if only2:
            problems.append(f"{len(only2)} weights exist only in model2, e.g. {only2[0]}")
        shapes = [
            k for k in model1.weights if k in model2.weights and model1.weights[k].shape != model2.weights[k].shape
        ]
        if shapes:
            key = shapes[0]
            problems.append(
                f"{len(shapes)} weights differ in shape, e.g. {key}: "
                f"{tuple(model1.weights[key].shape)} and {tuple(model2.weights[key].shape)}"
            )
    if problems:
        raise ValueError(f"{TAG} These models cannot be merged:\n- " + "\n- ".join(problems))


def check_ratios(ratios):
    for name, value in ratios.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{TAG} {name} must be a finite number between 0.0 and 1.0, got {value!r}")


def merged_dtype(weight):
    """Type of the in-memory result: model1's own, float32 if it is quantized."""
    if tensors.is_quantized(weight) or weight.dtype not in tensors.DTYPE_NAMES:
        return torch.float32
    return weight.dtype


def warn_non_finite(label, counts):
    if counts:
        nan = sum(c[0] for c in counts.values())
        inf = sum(c[1] for c in counts.values())
        logging.warning(
            "%s %s contains %d NaN and %d Inf values in %d tensors (e.g. %s). Merging anyway; "
            "the affected values stay NaN/Inf.",
            TAG,
            label,
            nan,
            inf,
            len(counts),
            next(iter(counts)),
        )


class ModelMergeAnima:
    """Merge two Anima models. Each value is model1's share: 1.0 = model1, 0.0 = model2."""

    DESCRIPTION = (
        "Merge two Anima (or Cosmos Predict 2 2B) models with Slerp or linear interpolation. "
        "Each value is the share of model1: 1.0 keeps model1, 0.0 takes model2."
    )
    CATEGORY = "model/merging/model specific"
    RETURN_TYPES = ("MODEL",)
    OUTPUT_TOOLTIPS = ("The merged model.",)
    FUNCTION = "merge"

    @classmethod
    def INPUT_TYPES(cls):
        ratio = ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01})
        return {
            "required": {
                "model1": ("MODEL", {"tooltip": "Kept at value 1.0. Its type is the type of the merged model."}),
                "model2": ("MODEL", {"tooltip": "Taken at value 0.0."}),
                "merge_mode": (
                    ["slerp", "linear"],
                    {"tooltip": "slerp: interpolate direction and norm per tensor. linear: weighted average."},
                ),
                **dict.fromkeys(GROUPS, ratio),
            }
        }

    def merge(self, model1, model2, merge_mode, **ratios):
        if merge_mode not in ("slerp", "linear"):
            raise ValueError(f"{TAG} unknown merge_mode: {merge_mode}")
        ratios = {group: ratios.get(group, 1.0) for group in GROUPS}
        check_ratios(ratios)
        native = core()

        first, second = Model(model1), Model(model2)
        check_compatible(first, second)

        merged = model1.clone()
        weights = dict(first.recipe.weights) if first.recipe else {}
        methods, bad1, bad2 = Counter(), {}, {}
        unmatched1, unmatched2 = Counter(), Counter()
        patches = {}
        progress = comfy.utils.ProgressBar(len(first.weights))

        for key in first.weights:
            comfy.model_management.throw_exception_if_processing_interrupted()
            name = key[len(PREFIX) :]
            group = next((g for g in GROUPS if name.startswith(g)), None)
            ratio = ratios[group] if group else 1.0
            terms1, terms2 = first.terms(key), second.terms(key)

            dtype = merged_dtype(first.weights[key])
            specs1, specs2 = tensors.specs(terms1), tensors.specs(terms2)
            unmatched1.update(set(tensors.unverified(terms1)))
            unmatched2.update(set(tensors.unverified(terms2)))
            method, c1, c2, nan1, inf1, nan2, inf2 = native.plan_merge(
                specs1, specs2, float(ratio), merge_mode, len(first.weights[key].shape) > 1, tensors.DTYPE_NAMES[dtype]
            )
            methods[method] += 1
            if nan1 or inf1:
                bad1[name] = (nan1, inf1)
            if nan2 or inf2:
                bad2[name] = (nan2, inf2)
            if method == "linear_overflow":
                logging.warning(
                    "%s %s: the Slerp result does not fit in %s, used linear interpolation", TAG, name, dtype
                )
            if method != "copy_model1":  # model1's weight stays as it is
                linear = tensors.combine(terms1, terms2, ratio, 1.0 - ratio) if method == "slerp" else None
                patches[key] = weights[key] = tensors.MergedWeight(
                    tensors.combine(terms1, terms2, c1, c2), dtype, linear
                )
            progress.update(1)

        # one call: add_patches walks the whole model every time
        for key in patches:
            merged.patches[key] = []  # the merged weight replaces whatever model1 had applied
        merged.add_patches(patches, 1.0, 1.0)

        warn_non_finite("model1", bad1)
        warn_non_finite("model2", bad2)
        for label, counts in (("model1", unmatched1), ("model2", unmatched2)):
            if counts:
                logging.warning("%s %s: %s", TAG, label, describe_unmatched(counts))
        origin = history.Merge(merge_mode, ratios, first.origin(), second.origin())
        merged.set_attachments(ATTACHMENT, Recipe(weights, origin))
        logging.info(
            "%s merged %d tensors: %s",
            TAG,
            len(first.weights),
            ", ".join(f"{method} {count}" for method, count in sorted(methods.items())),
        )
        return (merged,)


class ModelMergeAnimaSave:
    """Save the model, recomputing merged weights from their sources in float64."""

    DESCRIPTION = (
        "Save an Anima diffusion model. Merged weights are recomputed in float64 from the source "
        "models and rounded once to the chosen type."
    )
    CATEGORY = "model/merging/model specific"
    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL", {"tooltip": "The model to save."}),
                "filename_prefix": (
                    "STRING",
                    {
                        "default": "diffusion_models/anima_merge",
                        "tooltip": "File name prefix inside the output folder.",
                    },
                ),
                "save_dtype": (
                    list(SAVE_DTYPES),
                    {
                        "default": "BF16",
                        "tooltip": "Number type of the saved file. BF16 is the type of the official Anima models.",
                    },
                ),
                "record_metadata": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "label_on": "ON",
                        "label_off": "OFF",
                        "tooltip": "Write the merge history and the workflow into the file.",
                    },
                ),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO"},
        }

    def save(self, model, filename_prefix, save_dtype="BF16", record_metadata=True, prompt=None, extra_pnginfo=None):
        if save_dtype not in SAVE_DTYPES:
            raise ValueError(f"{TAG} unknown save_dtype: {save_dtype}")
        dtype = SAVE_DTYPES[save_dtype]
        core()
        source = Model(model)
        folder, filename, counter, _subfolder, _ = folder_paths.get_save_image_path(filename_prefix, self.output_dir)
        filename = f"{filename}_{counter:05}_.safetensors"

        # let ComfyUI decide the key names, using placeholders instead of weights
        keys = list(source.weights) + list(source.buffers)
        placeholders = {key[len(PREFIX) :]: torch.empty(0) for key in keys}
        original = {id(value): PREFIX + name for name, value in placeholders.items()}
        renamed = model.model.state_dict_for_saving(dict(placeholders))
        names = {original[id(value)]: name for name, value in renamed.items() if id(value) in original}
        if len(names) != len(keys):
            raise RuntimeError(f"{TAG} this ComfyUI version renames weights in an unsupported way")

        non_finite, saturated, unmatched = {}, Counter(), Counter()
        progress = comfy.utils.ProgressBar(len(keys))

        def weight(key, terms, linear):
            def produce():
                comfy.model_management.throw_exception_if_processing_interrupted()
                out, nan, inf, clamped = tensors.materialize(terms, dtype)
                if clamped and linear:
                    # the Slerp result does not fit the saved type: the linear one may
                    other = tensors.materialize(linear, dtype)
                    if other[3] < clamped:
                        out, nan, inf, clamped = other
                        logging.warning(
                            "%s %s: the Slerp result does not fit in %s, saved the linear interpolation",
                            TAG,
                            names[key],
                            save_dtype,
                        )
                unmatched.update(set(tensors.unverified(terms)))
                if nan or inf:
                    non_finite[names[key]] = (nan, inf)
                if clamped:
                    saturated[names[key]] = clamped
                progress.update(1)
                return out

            return produce

        entries = []
        for key in source.weights:
            terms = source.terms(key)
            produce = weight(key, terms, source.linear_fallback(key, terms))
            entries.append((names[key], dtype, source.weights[key].shape, produce))
        entries += [
            (names[key], value.dtype, value.shape, lambda value=value: tensors.on_cpu(value))
            for key, value in source.buffers.items()
        ]
        entries += [
            (name, value.dtype, value.shape, lambda value=value: value)
            for name, value in renamed.items()
            if id(value) not in original
        ]

        base = {}
        if record_metadata:
            records = {}
            head = history.resolve(source.origin(), records)
            head = history.add_save(records, head, save_dtype, filename)
            base = history.metadata(records, head)
            if not args.disable_metadata:
                if prompt is not None:
                    base["prompt"] = json.dumps(prompt)
                for key, value in (extra_pnginfo or {}).items():
                    base[key] = json.dumps(value)

        def metadata(data_sha256):
            result = {"format": "pt", **base}
            if record_metadata:
                result[history.DATA_HASH_KEY] = data_sha256
            warnings = describe_problems(non_finite, saturated, unmatched, save_dtype)
            if warnings:
                logging.warning("%s %s: %s", TAG, filename, warnings)
                result["anima_merge.warnings"] = warnings
            return result

        path = os.path.join(folder, filename)
        writer.write(path, entries, metadata, len(json.dumps(base).encode()) + 16384)
        logging.info("%s saved %s (%s)", TAG, path, save_dtype)
        return {}


def describe_unmatched(counts):
    """Text about weights that could not be taken from their file; its length is bounded."""
    examples = ", ".join(f"{name[:100]}: {count}" for name, count in counts.most_common(5))
    return (
        f"{sum(counts.values())} weights could not be matched to their source file ({examples}) and were "
        "used as ComfyUI held them in memory, which may be less precise than the file."
    )


def describe_problems(non_finite, saturated, unmatched, save_dtype):
    """Text for the warnings entry; its length is bounded."""
    lines = []
    if non_finite:
        nan = sum(c[0] for c in non_finite.values())
        inf = sum(c[1] for c in non_finite.values())
        examples = ", ".join(name[:200] for name in list(non_finite)[:5])
        lines.append(
            f"WARNING: this model contains NaN or Inf values ({nan} NaN, {inf} Inf in "
            f"{len(non_finite)} tensors, e.g. {examples}). It may produce broken images."
        )
    if saturated:
        lines.append(
            f"{sum(saturated.values())} values in {len(saturated)} tensors were beyond the "
            f"{save_dtype} range and were stored as the largest finite value."
        )
    if unmatched:
        lines.append(describe_unmatched(unmatched))
    return "\n".join(lines)


NODE_CLASS_MAPPINGS = {
    "ModelMergeAnima": ModelMergeAnima,
    "ModelMergeAnimaSave": ModelMergeAnimaSave,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ModelMergeAnima": "Model Merge Anima (Slerp / Linear)",
    "ModelMergeAnimaSave": "Model Merge Anima Save",
}
