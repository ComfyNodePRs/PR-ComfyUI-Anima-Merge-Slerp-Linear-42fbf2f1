# ComfyUI Anima Merge (Slerp / Linear)

Merge Anima models with Slerp or linear interpolation, with per-block and LLM adapter control.
Also works with Cosmos Predict 2 2B.

[![Tests](https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear/actions/workflows/test.yml/badge.svg)](https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear/actions/workflows/test.yml)
[![Build binaries](https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear/actions/workflows/build.yml/badge.svg)](https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear/actions/workflows/build.yml)

- **Slerp or linear**, with a separate slider for each of the 28 blocks, the embedders, the final layer and the LLM adapter
- **Computed in float64 on the CPU** by a Rust core, then rounded once to FP64, FP32, BF16 (default) or FP16
- **Light on memory**: merging only computes coefficients, and saving handles one tensor at a time
- **Merge history in the file**, which stays readable after merging merged models again and again
- **No build step and no extra Python packages**: binaries for Linux, macOS and Windows are included

## Install

With [comfy-cli](https://github.com/Comfy-Org/comfy-cli):

```bash
comfy node install comfyui-anima-merge-slerp-linear
```

Or clone into `custom_nodes`:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear
```

Restart ComfyUI. Both nodes are under **model → merging → model specific**.

## Quick start

```
Load Diffusion Model (A) ─ model1 ┐
                                  ├─ Model Merge Anima ── Model Merge Anima Save
Load Diffusion Model (B) ─ model2 ┘
```

1. Connect the two models. Every slider is **model1's share**: `1.0` keeps model1, `0.0` takes model2.
2. Sliders start at `1.0`, so **set them first**: with the defaults the result is model1.
3. Run. The file is written to `ComfyUI/output/diffusion_models/`.
4. To use it, move it to `ComfyUI/models/diffusion_models/`.

The merged `MODEL` can also go straight into a sampler to try a ratio before saving it.

## Nodes

### Model Merge Anima (Slerp / Linear)

| Input | Meaning |
|---|---|
| `model1`, `model2` | Two Anima models (or two Cosmos Predict 2 2B models) |
| `merge_mode` | `slerp` or `linear` |
| `x_embedder.`, `t_embedder.`, `t_embedding_norm.` | Input and timestep embedders |
| `blocks.0.` … `blocks.27.` | The 28 transformer blocks |
| `final_layer.` | Output layer |
| `llm_adapter.` | Anima's text adapter (no effect on Predict 2) |

**Slerp** turns the direction of each weight tensor along the arc between the two models and interpolates
its length, so merged weights do not shrink the way an average of two different directions does.

Some tensors have no meaningful arc and are merged **linearly** even in `slerp` mode: biases and other
1-D tensors, tensors under 64 elements, nearly parallel or opposite tensors (|cos| > 0.9995), tensors that
are almost zero, tensors holding NaN or Inf, and the rare case where the Slerp result would not fit in
model1's data type. The console shows how many tensors used each method.

### Model Merge Anima Save

| Input | Default | Meaning |
|---|---|---|
| `model` | | The model to save (merged or not) |
| `filename_prefix` | `diffusion_models/anima_merge` | Relative to ComfyUI's output folder |
| `save_dtype` | `BF16` | `FP64`, `FP32`, `BF16` or `FP16` |
| `record_metadata` | `ON` | Write the merge history and the workflow into the file |

The node recomputes every weight **from the original source models** in float64 and rounds it once, so a
chain of merges loses nothing on the way. Patches added after merging, such as LoRAs, are included.

| `save_dtype` | Approximate size of an Anima model |
|---|---|
| `BF16`, `FP16` | 4 GB |
| `FP32` | 8 GB |
| `FP64` | 17 GB |

When loading a file, ComfyUI picks the inference type for your device, so FP64 or FP32 storage does not by
itself mean FP64 or FP32 sampling. `FP16` has a much
smaller range than `BF16`; values beyond it are stored as the largest FP16 value and reported.

> ComfyUI's own save node also accepts the merged model, but it stores model1's data type and writes
> neither the merge history nor the warnings.

## Merge history

With `record_metadata` on, the file's safetensors metadata says how it was made. Every model file and every
step has an id derived from its content, so when you merge merged models, their histories are combined and
shared ancestors appear once.

```
Anima merge history, oldest first.
"model1 share" is the weight of model1: 1 keeps model1, 0 takes model2.

[f:1c9e4b0a7d21f3a8] model file "anima-base.safetensors"
    sha256 1c9e4b0a7d21f3a8…
[f:8b2d67c40e9a5511] model file "style.safetensors"
    sha256 8b2d67c40e9a5511…
[m:5a0f93e1b7c24d60] slerp merge of model1 [f:1c9e4b0a7d21f3a8] and model2 [f:8b2d67c40e9a5511]
    model1 share: x_embedder 1, t_embedder 1, t_embedding_norm 1, blocks 0-13 0.5, blocks 14-27 1, final_layer 1, llm_adapter 1
[s:77d1c0ab45e8f902] saved as BF16 from [m:5a0f93e1b7c24d60] on 2026-12-14
    file: "anima_merge_00001_.safetensors"

This file: [s:77d1c0ab45e8f902]
```

| Metadata key | Content |
|---|---|
| `anima_merge.history` | The text above |
| `anima_merge.record` | The same records as JSON |
| `anima_merge.data_sha256` | Hash of the weights, to notice if another tool rewrote them |
| `anima_merge.warnings` | Present if the weights contain NaN or Inf, or values had to be clamped |

Only file names are recorded, never folder paths. With the switch off, no history, workflow or prompt is
written; the warnings still are.

What the history cannot tell: LoRA names (only the number of tensors changed), the origin of a model whose
loader does not record a file path, and anything a tool that strips metadata has removed.

## NaN and Inf

Models containing NaN or Inf are **merged anyway**. The affected values stay NaN or Inf, the console says
which tensors they are, and the saved file carries a warning. A slider set to `0.0` or `1.0` copies that
side exactly, so NaN or Inf on the other side does not spread.

## Compatibility

**Models**

- Anima with Anima, or Cosmos Predict 2 2B with Cosmos Predict 2 2B (28 blocks).
- The model class, weight names and shapes must match exactly. Otherwise the node stops with an error that
  says what differs. This covers Anima with Predict 2, and the 14B models.
- FP32, FP16, BF16 and FP8 (including ComfyUI's quantized formats) can be mixed freely. Loaders that keep
  weights in their own formats, such as GGUF, are not tested.
- Diffusion model weights only; text encoders and VAE are not touched.

**Platforms**

| OS | Architectures |
|---|---|
| Linux (glibc 2.28 or newer) | x86_64, aarch64 |
| macOS 11 or newer | Universal (Apple Silicon and Intel) |
| Windows | x86_64, ARM64 |

Python 3.12 to 3.15, including the free-threaded build of 3.15. All merging runs on the CPU.

## Build from source

Needed only if you change the Rust code. You need [Rust](https://rustup.rs/) and Python 3.12 or newer.

```bash
rustup component add llvm-tools-preview          # for profile-guided optimisation
python scripts/build_native.py                   # writes bin/<platform>/
python scripts/build_native.py --python-t python3.15t   # also the free-threaded binary
```

On Linux this also runs BOLT (`apt install bolt-19`, or pass `--no-bolt`).

```bash
python -m pytest tests                           # core tests
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests     # plus the node tests
```

## Technical design

### Layout

| Path | Role |
|---|---|
| `rust/core` | Conversions, statistics, coefficients, evaluation (no Python) |
| `rust/py` | PyO3 bindings (`abi3` for 3.12+, `abi3t` for free-threaded 3.15+) |
| `nodes.py` | The two nodes, compatibility checks |
| `tensors.py` | Weights as combinations of source tensors; the ComfyUI patch |
| `history.py` | Merge records |
| `writer.py` | Streaming safetensors writer |
| `native.py` | Picks the binary in `bin/` |

Tensors are handed to Rust as buffers over their CPU memory, without copies, and the GIL is released while
Rust works.

### Weights are expressions

A merged weight is stored as `Σ coefficient × source`, where a source is a tensor exactly as a loaded model
holds it. Merging two expressions is again such a sum: coefficients are multiplied through and equal sources
are added up. A chain of any length is therefore evaluated directly from the originals, with a single final
rounding.

A source that its layer has to convert (quantized FP8 and the like) is dequantized when needed. A weight that
another node patched (LoRA) is evaluated in float64 and the patches are applied to it in float64.

### Merge math

With `r` = model1's share:

- **Linear:** `out = r·a + (1−r)·b`
- **Slerp:** with `θ = acos(a·b / |a||b|)` and `q = |b| / |a|`:
  `c1 = sin(rθ)/sin θ · (r + (1−r)q)`, `c2 = sin((1−r)θ)/sin θ · (r/q + (1−r))`, `out = c1·a + c2·b`.
  The direction moves along the arc and the norm is `r|a| + (1−r)|b|`.

The sign of `b` is never flipped: `v` and `−v` are different weights. Norms are computed with power-of-two
scaling, so they neither overflow nor underflow.

### Numerics

- Every supported type widens to float64 without loss.
- Narrowing happens once, to nearest with ties to even. BF16 and FP16 go through float32 with round-to-odd,
  which avoids the double rounding of a plain float64 → float32 → 16-bit conversion.
- A finite value too large for the target becomes the largest finite value, never Inf.
- Ratios 0 and 1 are copies; there is no `0 × Inf`.
- Work is split into fixed chunks and sums are accumulated in a fixed order. No fused multiply-add is used,
  so the bits do not depend on the thread count or the instruction set. AVX2 and AVX-512 variants are chosen
  at run time on x86_64.

### ComfyUI integration

The merge node returns a clone of model1 whose patches are lazy weight adapters. ComfyUI builds a merged
weight (in model1's type) only when it needs it, and the adapter keeps it so that low-VRAM patching does not
recompute it at every step. Core nodes such as `ModelMergeSimple` can consume the result.

The save node evaluates one tensor at a time straight into the target type and writes it out. The header is
written last, into space reserved for it, and the file appears under its final name only when complete.

### Record ids

`f:` is the start of the file's SHA-256. `m:` hashes the mode, both parent ids and all shares. `s:` hashes the
parent id and the data type. Identical steps therefore get identical ids, which is what makes histories from
different files combine cleanly.

### Release builds

[`build.yml`](.github/workflows/build.yml) runs on any branch when the native sources change:

| Platform | Optimisation |
|---|---|
| Linux x86_64 / aarch64 | fat LTO, PGO (in `manylinux_2_28`), BOLT |
| macOS | fat LTO, PGO on Apple Silicon and on Intel, combined with `lipo` |
| Windows x86_64 / ARM64 | fat LTO, PGO |

BOLT only supports the Linux binary format. The binaries are tested on their platforms and committed to
`bin/` with `SHA256SUMS`, `BUILD_INFO.json` and a build provenance attestation:

```bash
gh attestation verify bin/linux-x86_64/_anima_merge_core.abi3.so --repo rikunarita/ComfyUI-Anima-Merge-Slerp-Linear
```

On Intel Macs and Windows on Arm, only the core is tested: there is no current PyTorch package for them on
PyPI.

## License

[MIT](LICENSE)
