# ComfyUI Anima Merge (Slerp / Linear)

<p align="center">
  <img alt="ComfyUI Anima Merge (Slerp / Linear)" src="assets/anima-merge-thumbnail.svg" width="860">
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.ja.md">日本語</a> | <b>简体中文</b> | <a href="README.zh-TW.md">繁體中文</a>
</p>

<p align="center">
  <a href="https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear/actions/workflows/test.yml"><img alt="Tests" src="https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear/actions/workflows/test.yml/badge.svg"></a>
  <a href="https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear/actions/workflows/build.yml"><img alt="Build binaries" src="https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear/actions/workflows/build.yml/badge.svg"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-blue"></a>
  <br>
  <a href="https://www.python.org/"><img alt="Python 3.12–3.15" src="https://img.shields.io/badge/Python-3.12--3.15-3776AB?logo=python&logoColor=white"></a>
  <a href="https://www.rust-lang.org/"><img alt="Rust 2024" src="https://img.shields.io/badge/Rust-edition_2024-000000?logo=rust&logoColor=white"></a>
  <img alt="JavaScript ES2026" src="https://img.shields.io/badge/JavaScript-ES2026-F7DF1E?logo=javascript&logoColor=black">
  <br>
  <a href="https://github.com/Comfy-Org/ComfyUI"><img alt="ComfyUI 0.49.1 tested" src="https://img.shields.io/badge/ComfyUI_tested-0.49.1-1f1f1f"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/huggingface/safetensors"><img alt="safetensors" src="https://img.shields.io/badge/safetensors-FFD21E?logo=huggingface&logoColor=black"></a>
  <a href="https://pyo3.rs/"><img alt="PyO3 0.30" src="https://img.shields.io/badge/PyO3-0.30-CE412B"></a>
  <a href="https://github.com/rayon-rs/rayon"><img alt="Rayon 1.12" src="https://img.shields.io/badge/Rayon-1.12-8A2BE2"></a>
  <br>
  <img alt="Linux x86_64 and aarch64" src="https://img.shields.io/badge/Linux-x86__64_%7C_aarch64-FCC624?logo=linux&logoColor=black">
  <img alt="macOS Universal2" src="https://img.shields.io/badge/macOS-Universal_2_(Intel_%7C_Apple_Silicon)-000000?logo=apple&logoColor=white">
  <img alt="Windows x86_64 and ARM64" src="https://img.shields.io/badge/Windows-x86__64_%7C_ARM64-0078D4">
  <br>
  <img alt="Verified on Intel and AMD x86_64" src="https://img.shields.io/badge/verified-Intel_%7C_AMD_x86__64-2ea44f">
</p>

使用 Slerp 或线性插值合并 Anima 模型，可分别设置各层以及 LLM 适配器的比例。
也适用于 Cosmos Predict 2 2B。

## 特性

- **Slerp 或线性**可选；28 个层、各嵌入器、最终层和 LLM 适配器都有独立滑块
- **界面内的层说明**：把指针移到滑块上，节点旁边会显示该层的作用
- **高精度**：从模型文件读取权重，在 CPU 上以 float64 计算，只舍入一次到 FP64、FP32、BF16（默认）或 FP16
- **省内存**：合并时只计算系数，保存时逐个处理张量
- **把合并历史写入文件**，即使反复合并已合并的模型也依然可读
- **无需编译、无需额外的 Python 包**：附带 Linux、macOS 和 Windows 的二进制文件
- 支持**英语、日语、简体中文和繁体中文**，跟随 ComfyUI 的语言设置
- **Intel / AMD x86_64 已验证**：每次构建都会自动测试，并已在真实的 ComfyUI 中确认

## 安装

使用 [comfy-cli](https://github.com/Comfy-Org/comfy-cli)：

```bash
comfy node install comfyui-anima-merge-slerp-linear
```

或克隆到 `custom_nodes`：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear
```

重启 ComfyUI。两个节点位于 **model → merging → model specific**。

## 快速上手

```text
Load Diffusion Model (A) ─ model1 ┐
                                  ├─ Model Merge Anima ── Model Merge Anima Save
Load Diffusion Model (B) ─ model2 ┘
```

1. 连接两个模型。所有滑块都表示 **model1 的占比**：`1.0` 保留 model1，`0.0` 使用 model2。
2. 滑块默认为 `1.0`，**请先设置数值**：保持默认时输出就是 model1。
3. 运行。文件会写入 `ComfyUI/output/diffusion_models/`。
4. 使用前，请把它移到 `ComfyUI/models/diffusion_models/`。

合并得到的 `MODEL` 也可以直接接到采样器，在保存之前先试用比例。

## 节点

### Model Merge Anima (Slerp / Linear)

| 输入                                              | 含义                                               |
| ------------------------------------------------- | -------------------------------------------------- |
| `model1`, `model2`                                | 两个 Anima 模型（或两个 Cosmos Predict 2 2B 模型） |
| `merge_mode`                                      | `slerp` 或 `linear`                                |
| `x_embedder.`, `t_embedder.`, `t_embedding_norm.` | 输入与时间步嵌入器                                 |
| `blocks.0.` … `blocks.27.`                        | 28 个 Transformer 层                               |
| `final_layer.`                                    | 输出层                                             |
| `llm_adapter.`                                    | Anima 的文本适配器（对 Predict 2 无效）            |

指针停在层滑块上以及拖动滑块时，节点旁边会显示该层的说明。说明**仅供参考，并不保证效果**：`blocks.0.` 至
`blocks.27.` 的说明概括自 [crody 关于 Anima 合并的文章](https://note.com/crody/n/n691b389d46d0)（日语，内容为作者的经验），
其余部分根据模型结构撰写。

**Slerp** 让每个权重张量的方向沿着两个模型之间的弧线转动，模长则单独插值，因此合并后的权重不会像直接平均两个
不同方向那样变小。

有些张量谈不上弧线，即使在 `slerp` 模式下也按**线性**合并：偏置等一维张量、元素少于 64 的张量、几乎平行或相反的
张量（|cos| > 0.9995）、几乎为零的张量、含 NaN 或 Inf 的张量，以及 Slerp 结果超出 model1 类型或保存类型范围的
罕见情况。控制台会显示每种方式处理了多少张量。

### Model Merge Anima Save

| 输入              | 默认值                         | 含义                             |
| ----------------- | ------------------------------ | -------------------------------- |
| `model`           |                                | 要保存的模型（合并与否均可）     |
| `filename_prefix` | `diffusion_models/anima_merge` | 相对于 ComfyUI 的输出文件夹      |
| `save_dtype`      | `BF16`                         | `FP64`、`FP32`、`BF16` 或 `FP16` |
| `record_metadata` | `ON`                           | 将合并历史和工作流写入文件       |

| `save_dtype`   | Anima 模型的大致大小 |
| -------------- | -------------------- |
| `BF16`, `FP16` | 4 GB                 |
| `FP32`         | 8 GB                 |
| `FP64`         | 17 GB                |

加载文件时，ComfyUI 会按设备选择推理类型，因此以 FP64 或 FP32 保存并不代表以该精度采样。`FP16` 的范围远小于
`BF16`，超出的值会存为 FP16 的最大值并给出提示。

> ComfyUI 自带的保存节点也能保存合并结果，但使用 model1 的数据类型，且不写入合并历史和警告。

## 精度

ComfyUI 加载模型时可能会转换权重（例如在偏好 BF16 的 GPU 上把 FP32 转成 BF16）。合并转换后的权重会损失精度，
因此本节点从 safetensors 文件读取权重。只有当文件中的张量转换为加载类型后与已加载的张量完全一致时，才会使用它。

- 保存节点从这些原始权重以 float64 重新计算并只舍入一次，因此连续多次合并不会在中间损失精度。合并之后添加的
  LoRA 等补丁也会包含在内。
- 如果某个权重无法与文件对应（被其他节点在内存中修改、文件被替换，或模型并非来自 safetensors 文件），则使用内存
  中的权重。控制台会提示，保存的文件中也会记录警告。
- **其他**节点混入的部分（例如核心合并节点的第二个模型），使用 ComfyUI 内存中的值。
- 采样预览使用 model1 的数据类型。精确结果是保存的文件。

## 合并历史

开启 `record_metadata` 时，文件的 safetensors 元数据会记录它的制作过程。每个模型文件和每个步骤都有由内容决定的
ID，因此合并已合并的模型时，它们的历史会被整合，共同的祖先只出现一次。历史文本为英文。

```text
Anima merge history, oldest first.
"model1 share" is the weight of model1: 1 keeps model1, 0 takes model2.

[f:1c9e4b0a7d21f3a8] model file "anima-base.safetensors"
    sha256 1c9e4b0a7d21f3a8…
[f:8b2d67c40e9a5511] model file "style.safetensors"
    sha256 8b2d67c40e9a5511…
[m:5a0f93e1b7c24d60] slerp merge of model1 [f:1c9e4b0a7d21f3a8] and model2 [f:8b2d67c40e9a5511]
    model1 share: x_embedder 1, t_embedder 1, t_embedding_norm 1, blocks 0-13 0.5, blocks 14-27 1, final_layer 1, llm_adapter 1
[s:77d1c0ab45e8f902] saved as BF16 from [m:5a0f93e1b7c24d60] on 2026-12-15
    file: "anima_merge_00001_.safetensors"

This file: [s:77d1c0ab45e8f902]
```

| 元数据键                  | 内容                                                   |
| ------------------------- | ------------------------------------------------------ |
| `anima_merge.history`     | 上面的文本                                             |
| `anima_merge.record`      | 同一记录的 JSON 形式                                   |
| `anima_merge.data_sha256` | 权重的哈希，用于发现其他工具的改写                     |
| `anima_merge.warnings`    | NaN 或 Inf、被限制到最大值的数值、无法与文件对应的权重 |

只记录文件名，不记录文件夹路径。关闭开关后不写入历史、工作流和提示词，但仍写入警告。

历史无法告知的内容：LoRA 的名称（只有改动的张量数量，以及随补丁不同而不同的 ID）、加载器未记录文件路径的模型
来源，以及被会清除元数据的工具删掉的内容。

## NaN 与 Inf

含有 NaN 或 Inf 的模型**照常合并**。受影响的值保持为 NaN 或 Inf，控制台会列出相关张量，保存的文件带有警告。
滑块为 `0.0` 或 `1.0` 时原样复制对应一侧，另一侧的 NaN 或 Inf 不会扩散。

## 兼容性

- Anima 与 Anima，或 Cosmos Predict 2 2B 与 Cosmos Predict 2 2B（28 层）。
- 模型类、权重名称和形状必须完全一致，否则节点会停止并说明差异。这也包括 Anima 与 Predict 2 的组合以及 14B 模型。
- FP32、FP16、BF16 和 FP8（包括 ComfyUI 的量化格式）可任意组合。以自有格式保存权重的加载器（如 GGUF）未经测试。
- 只处理扩散模型权重，不改动文本编码器和 VAE。
- Linux 需要 glibc 2.28 或更高版本，macOS 需要 11 或更高版本。支持 Python 3.12 至 3.15（含 3.15 的自由线程版）。
  合并全部在 CPU 上进行。
- 节点名、滑块名、日志、错误信息和文件元数据均为英文。

### 验证情况

| 平台                                     | 验证方式                                                                   |
| ---------------------------------------- | -------------------------------------------------------------------------- |
| **Intel / AMD x86_64**（Linux、Windows） | **已验证**：每次构建都用 ComfyUI 运行完整测试，并已在真实的 ComfyUI 中确认 |
| Linux aarch64、Apple Silicon             | 每次构建都用 ComfyUI 运行完整测试                                          |
| Intel Mac、Windows ARM64                 | 仅测试 Rust 核心（PyPI 上没有适用的当前 PyTorch）                          |

## 从源码构建

仅在修改 Rust 代码时需要。请准备 [Rust](https://rustup.rs/) 和 Python 3.12 或更高版本。

```bash
rustup component add llvm-tools-preview                 # for profile-guided optimisation
python scripts/build_native.py                          # writes bin/<platform>/
python scripts/build_native.py --python-t python3.15t   # also the free-threaded binary
```

在 Linux 上还会运行 BOLT（`apt install bolt-23`，或使用 `--no-bolt` 跳过）。

```bash
python -m pytest tests                                 # core tests
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests   # plus the node tests
```

## 技术设计

### 目录结构

| 路径                | 作用                                                      |
| ------------------- | --------------------------------------------------------- |
| `rust/core`         | 类型转换、统计量、系数、求值（不依赖 Python）             |
| `rust/py`           | PyO3 绑定（3.12+ 用 `abi3`，自由线程版 3.15+ 用 `abi3t`） |
| `nodes.py`          | 两个节点与兼容性检查                                      |
| `tensors.py`        | 以源张量组合表示的权重；ComfyUI 补丁                      |
| `originals.py`      | 读取并核对源文件中的权重                                  |
| `history.py`        | 合并记录                                                  |
| `writer.py`         | 流式 safetensors 写入                                     |
| `native.py`         | 选择 `bin/` 中的二进制文件                                |
| `web/js`, `locales` | 层说明与翻译                                              |

张量以其 CPU 内存缓冲区的形式传给 Rust，不做复制；Rust 计算时会释放 GIL。

### 权重即表达式

合并后的权重保存为 `Σ 系数 × 源张量`。两个表达式的合并仍是这样的和：系数相乘，相同的源张量相加。因此无论合并
多少次，都直接从原始值计算，只在最后舍入一次。

源张量取自模型文件（内存映射）；当两者字节相同或无法对应时使用内存中的张量。量化权重以 float64 还原。被其他节点
打过补丁（LoRA）的权重以 float64 求值，补丁也以 float64 应用。

### 合并公式

设 `r` 为 model1 的占比：

- **线性：** `out = r·a + (1−r)·b`
- **Slerp：** 令 `θ = acos(a·b / |a||b|)`、`q = |b| / |a|`，
  `c1 = sin(rθ)/sin θ · (r + (1−r)q)`，`c2 = sin((1−r)θ)/sin θ · (r/q + (1−r))`，`out = c1·a + c2·b`。
  方向沿弧线移动，范数为 `r|a| + (1−r)|b|`。

绝不翻转 `b` 的符号：`v` 与 `−v` 是不同的权重。范数用 2 的幂缩放后计算，不会上溢或下溢。

### 数值处理

- 所有支持的类型都能无损扩展到 float64。
- 只缩窄一次，采用四舍六入五成双。BF16 和 FP16 经由“舍入到奇数”的 float32，避免 float64 → float32 → 16 位的
  二次舍入。
- 超出目标类型范围的有限值记为最大有限值，而不是 Inf。
- 比例 0 和 1 直接复制，不会出现 `0 × Inf`。
- 计算按固定大小分块、按固定顺序求和，且不使用融合乘加指令，因此结果与线程数和指令集无关。x86_64 上在运行时
  选择 AVX2 或 AVX-512 版本。

### 与 ComfyUI 的集成

合并节点返回 model1 的副本，其补丁是延迟求值的权重适配器。合并后的权重只在 ComfyUI 需要时（以 model1 的类型）
生成并保留，避免低显存模式每一步都重新计算。当其他节点以 float64 计算时，会得到 float64 值。`ModelMergeSimple`
等核心节点可以使用合并结果。

保存节点逐个张量直接求值为目标类型并写出。文件头最后写入预留空间，文件完整后才使用最终名称。

层说明是一个小型前端扩展，同时适用于经典画布和 Nodes 2.0，且从不拦截指针事件。

### 记录 ID

`f:` 是文件 SHA-256 的开头部分。`m:` 对方式、两个父 ID 和全部比例取哈希，`x:` 对父 ID 和补丁取哈希，`s:` 对父 ID
和数据类型取哈希。相同的步骤得到相同的 ID，因此来自不同文件的历史可以干净地合并。

`e:` 表示保存之后权重被其他工具改写过的文件，`u:` 表示无法根据文件确认的模型（ID 为随机值，因此不会与其他模型
混为一谈）。

### 发布构建

当原生代码变化时，[`build.yml`](.github/workflows/build.yml) 会在任意分支上运行：

| 平台                   | 优化                                                        |
| ---------------------- | ----------------------------------------------------------- |
| Linux x86_64 / aarch64 | fat LTO、PGO（在 `manylinux_2_28` 中）、BOLT                |
| macOS                  | fat LTO，Apple Silicon 与 Intel 分别做 PGO 后用 `lipo` 合并 |
| Windows x86_64 / ARM64 | fat LTO、PGO                                                |

BOLT 只支持 Linux 的二进制格式。二进制文件在各自平台测试后，连同 `SHA256SUMS`、`BUILD_INFO.json` 和构建来源证明
一起提交到 `bin/`：

BOLT 会改写程序头，因此构建的最后会恢复 `PT_GNU_STACK` 头。没有它，glibc 2.41 及更新版本会拒绝加载该库。Linux 任务在 Ubuntu 26.04 上运行并检查这一点。

```bash
gh attestation verify bin/linux-x86_64/_anima_merge_core.abi3.so --repo rikunarita/ComfyUI-Anima-Merge-Slerp-Linear
```

Intel Mac 和 Windows on Arm 在 PyPI 上没有当前版本的 PyTorch，因此只测试核心部分。

### 发布

当 `main` 上 `pyproject.toml` 的 `version` 发生变化时，[`publish.yml`](.github/workflows/publish.yml) 会通过 [publish-node-action](https://github.com/Comfy-Org/publish-node-action) 发布到 Comfy Registry。也可以手动运行；若 `bin/` 比源码旧则会停止。需要仓库密钥 `REGISTRY_ACCESS_TOKEN`。

## 许可证

[MIT](LICENSE)
