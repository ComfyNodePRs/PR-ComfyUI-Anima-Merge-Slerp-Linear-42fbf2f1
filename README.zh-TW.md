# ComfyUI Anima Merge (Slerp / Linear)

<p align="center">
  <img alt="ComfyUI Anima Merge (Slerp / Linear)" src="assets/anima-merge-thumbnail.svg" width="860">
</p>

<p align="center">
  <a href="README.md">English</a> | <a href="README.ja.md">日本語</a> | <a href="README.zh-CN.md">简体中文</a> | <b>繁體中文</b>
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

使用 Slerp 或線性插值合併 Anima 模型，可分別設定各層以及 LLM 轉接器的比例。
也適用於 Cosmos Predict 2 2B。

## 特色

- **Slerp 或線性**可選；28 個層、各嵌入器、最終層和 LLM 轉接器都有獨立滑桿
- **介面內的層說明**：把游標移到滑桿上，節點旁邊會顯示該層的作用
- **高精度**：從模型檔案讀取權重，在 CPU 上以 float64 計算，只捨入一次到 FP64、FP32、BF16（預設）或 FP16
- **省記憶體**：合併時只計算係數，儲存時逐一處理張量
- **把合併歷史寫入檔案**，即使反覆合併已合併的模型仍可閱讀
- **不必編譯、不必額外的 Python 套件**：附上 Linux、macOS 和 Windows 的二進位檔
- 支援**英文、日文、簡體中文和繁體中文**，依照 ComfyUI 的語言設定
- **Intel / AMD x86_64 已驗證**：每次建置都會自動測試，並已在真實的 ComfyUI 中確認

## 安裝

使用 [comfy-cli](https://github.com/Comfy-Org/comfy-cli)：

```bash
comfy node install comfyui-anima-merge-slerp-linear
```

或複製到 `custom_nodes`：

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear
```

重新啟動 ComfyUI。兩個節點位於 **model → merging → model specific**。

## 快速上手

```text
Load Diffusion Model (A) ─ model1 ┐
                                  ├─ Model Merge Anima ── Model Merge Anima Save
Load Diffusion Model (B) ─ model2 ┘
```

1. 連接兩個模型。所有滑桿都表示 **model1 的占比**：`1.0` 保留 model1，`0.0` 使用 model2。
2. 滑桿預設為 `1.0`，**請先設定數值**：維持預設時輸出就是 model1。
3. 執行。檔案會寫入 `ComfyUI/output/diffusion_models/`。
4. 使用前，請把它移到 `ComfyUI/models/diffusion_models/`。

合併得到的 `MODEL` 也可以直接接到取樣器，在儲存之前先試用比例。

## 節點

### Model Merge Anima (Slerp / Linear)

| 輸入                                              | 含義                                               |
| ------------------------------------------------- | -------------------------------------------------- |
| `model1`, `model2`                                | 兩個 Anima 模型（或兩個 Cosmos Predict 2 2B 模型） |
| `merge_mode`                                      | `slerp` 或 `linear`                                |
| `x_embedder.`, `t_embedder.`, `t_embedding_norm.` | 輸入與時間步嵌入器                                 |
| `blocks.0.` … `blocks.27.`                        | 28 個 Transformer 層                               |
| `final_layer.`                                    | 輸出層                                             |
| `llm_adapter.`                                    | Anima 的文字轉接器（對 Predict 2 無效）            |

游標停在層滑桿上以及拖曳滑桿時，節點旁邊會顯示該層的說明。說明**僅供參考，並不保證效果**：`blocks.0.` 至
`blocks.27.` 的說明摘要自 [crody 關於 Anima 合併的文章](https://note.com/crody/n/n691b389d46d0)（日文，內容為作者的經驗），
其餘部分依模型結構撰寫。

**Slerp** 讓每個權重張量的方向沿著兩個模型之間的弧線轉動，長度則另外插值，因此合併後的權重不會像直接平均兩個
不同方向那樣變小。

有些張量談不上弧線，即使在 `slerp` 模式下也以**線性**合併：偏置等一維張量、元素少於 64 的張量、幾乎平行或相反的
張量（|cos| > 0.9995）、幾乎為零的張量、含 NaN 或 Inf 的張量，以及 Slerp 結果超出 model1 型別或儲存型別範圍的
罕見情況。主控台會顯示每種方式處理了多少張量。

### Model Merge Anima Save

| 輸入              | 預設值                         | 含義                             |
| ----------------- | ------------------------------ | -------------------------------- |
| `model`           |                                | 要儲存的模型（合併與否皆可）     |
| `filename_prefix` | `diffusion_models/anima_merge` | 相對於 ComfyUI 的輸出資料夾      |
| `save_dtype`      | `BF16`                         | `FP64`、`FP32`、`BF16` 或 `FP16` |
| `record_metadata` | `ON`                           | 將合併歷史和工作流程寫入檔案     |

| `save_dtype`   | Anima 模型的大約大小 |
| -------------- | -------------------- |
| `BF16`, `FP16` | 4 GB                 |
| `FP32`         | 8 GB                 |
| `FP64`         | 17 GB                |

載入檔案時，ComfyUI 會依裝置選擇推論型別，因此以 FP64 或 FP32 儲存並不代表以該精度取樣。`FP16` 的範圍遠小於
`BF16`，超出的值會存為 FP16 的最大值並給出提示。

> ComfyUI 內建的儲存節點也能儲存合併結果，但使用 model1 的資料型別，且不寫入合併歷史和警告。

## 精度

ComfyUI 載入模型時可能會轉換權重（例如在偏好 BF16 的 GPU 上把 FP32 轉成 BF16）。合併轉換後的權重會損失精度，
因此本節點從 safetensors 檔案讀取權重。只有當檔案中的張量轉換為載入型別後與已載入的張量完全一致時，才會使用它。

- 儲存節點從這些原始權重以 float64 重新計算並只捨入一次，因此連續多次合併不會在中途損失精度。合併之後加入的
  LoRA 等修補也會包含在內。
- 如果某個權重無法與檔案對應（被其他節點在記憶體中修改、檔案被替換，或模型並非來自 safetensors 檔案），則使用
  記憶體中的權重。主控台會提示，儲存的檔案中也會記錄警告。
- **其他**節點混入的部分（例如核心合併節點的第二個模型），使用 ComfyUI 記憶體中的值。
- 取樣預覽使用 model1 的資料型別。精確結果是儲存的檔案。

## 合併歷史

開啟 `record_metadata` 時，檔案的 safetensors 中繼資料會記錄它的製作過程。每個模型檔案和每個步驟都有由內容決定的
ID，因此合併已合併的模型時，它們的歷史會被整合，共同的祖先只出現一次。歷史文字為英文。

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

| 中繼資料鍵                | 內容                                                   |
| ------------------------- | ------------------------------------------------------ |
| `anima_merge.history`     | 上面的文字                                             |
| `anima_merge.record`      | 同一記錄的 JSON 形式                                   |
| `anima_merge.data_sha256` | 權重的雜湊，用於發現其他工具的改寫                     |
| `anima_merge.warnings`    | NaN 或 Inf、被限制到最大值的數值、無法與檔案對應的權重 |

只記錄檔名，不記錄資料夾路徑。關閉開關後不寫入歷史、工作流程和提示詞，但仍寫入警告。

歷史無法告知的內容：LoRA 的名稱（只有變動的張量數量，以及隨修補不同而不同的 ID）、載入器未記錄檔案路徑的模型
來源，以及被會清除中繼資料的工具刪掉的內容。

## NaN 與 Inf

含有 NaN 或 Inf 的模型**照常合併**。受影響的值維持 NaN 或 Inf，主控台會列出相關張量，儲存的檔案帶有警告。
滑桿為 `0.0` 或 `1.0` 時原樣複製對應一側，另一側的 NaN 或 Inf 不會擴散。

## 相容性

- Anima 與 Anima，或 Cosmos Predict 2 2B 與 Cosmos Predict 2 2B（28 層）。
- 模型類別、權重名稱和形狀必須完全一致，否則節點會停止並說明差異。這也包括 Anima 與 Predict 2 的組合以及 14B 模型。
- FP32、FP16、BF16 和 FP8（包括 ComfyUI 的量化格式）可任意組合。以自有格式儲存權重的載入器（如 GGUF）未經測試。
- 只處理擴散模型權重，不更動文字編碼器和 VAE。
- Linux 需要 glibc 2.28 或更新版本，macOS 需要 11 或更新版本。支援 Python 3.12 至 3.15（含 3.15 的自由執行緒版）。
  合併全部在 CPU 上進行。
- 節點名稱、滑桿名稱、記錄訊息、錯誤訊息和檔案中繼資料皆為英文。

### 驗證情況

| 平台                                     | 驗證方式                                                                   |
| ---------------------------------------- | -------------------------------------------------------------------------- |
| **Intel / AMD x86_64**（Linux、Windows） | **已驗證**：每次建置都用 ComfyUI 執行完整測試，並已在真實的 ComfyUI 中確認 |
| Linux aarch64、Apple Silicon             | 每次建置都用 ComfyUI 執行完整測試                                          |
| Intel Mac、Windows ARM64                 | 僅測試 Rust 核心（PyPI 上沒有適用的目前 PyTorch）                          |

## 從原始碼建置

僅在修改 Rust 程式碼時需要。請準備 [Rust](https://rustup.rs/) 和 Python 3.12 或更新版本。

```bash
rustup component add llvm-tools-preview                 # for profile-guided optimisation
python scripts/build_native.py                          # writes bin/<platform>/
python scripts/build_native.py --python-t python3.15t   # also the free-threaded binary
```

在 Linux 上還會執行 BOLT（`apt install bolt-23`，或使用 `--no-bolt` 略過）。

```bash
python -m pytest tests                                 # core tests
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests   # plus the node tests
```

## 技術設計

### 目錄結構

| 路徑                | 作用                                                        |
| ------------------- | ----------------------------------------------------------- |
| `rust/core`         | 型別轉換、統計量、係數、求值（不依賴 Python）               |
| `rust/py`           | PyO3 綁定（3.12+ 用 `abi3`，自由執行緒版 3.15+ 用 `abi3t`） |
| `nodes.py`          | 兩個節點與相容性檢查                                        |
| `tensors.py`        | 以來源張量組合表示的權重；ComfyUI 修補                      |
| `originals.py`      | 讀取並核對來源檔案中的權重                                  |
| `history.py`        | 合併記錄                                                    |
| `writer.py`         | 串流 safetensors 寫入                                       |
| `native.py`         | 選擇 `bin/` 中的二進位檔                                    |
| `web/js`, `locales` | 層說明與翻譯                                                |

張量以其 CPU 記憶體緩衝區的形式傳給 Rust，不做複製；Rust 計算時會釋放 GIL。

### 權重即運算式

合併後的權重儲存為 `Σ 係數 × 來源張量`。兩個運算式的合併仍是這樣的和：係數相乘，相同的來源張量相加。因此無論
合併多少次，都直接從原始值計算，只在最後捨入一次。

來源張量取自模型檔案（記憶體對映）；當兩者位元組相同或無法對應時使用記憶體中的張量。量化權重以 float64 還原。
被其他節點修補過（LoRA）的權重以 float64 求值，修補也以 float64 套用。

### 合併公式

設 `r` 為 model1 的占比：

- **線性：** `out = r·a + (1−r)·b`
- **Slerp：** 令 `θ = acos(a·b / |a||b|)`、`q = |b| / |a|`，
  `c1 = sin(rθ)/sin θ · (r + (1−r)q)`，`c2 = sin((1−r)θ)/sin θ · (r/q + (1−r))`，`out = c1·a + c2·b`。
  方向沿弧線移動，範數為 `r|a| + (1−r)|b|`。

絕不翻轉 `b` 的符號：`v` 與 `−v` 是不同的權重。範數以 2 的冪縮放後計算，不會上溢或下溢。

### 數值處理

- 所有支援的型別都能無損擴展到 float64。
- 只縮窄一次，採用四捨六入五成雙。BF16 和 FP16 經由「捨入到奇數」的 float32，避免 float64 → float32 → 16 位元的
  二次捨入。
- 超出目標型別範圍的有限值記為最大有限值，而不是 Inf。
- 比例 0 和 1 直接複製，不會出現 `0 × Inf`。
- 計算依固定大小分塊、依固定順序求和，且不使用融合乘加指令，因此結果與執行緒數和指令集無關。x86_64 上在執行時
  選擇 AVX2 或 AVX-512 版本。

### 與 ComfyUI 的整合

合併節點傳回 model1 的副本，其修補是延遲求值的權重轉接器。合併後的權重只在 ComfyUI 需要時（以 model1 的型別）
產生並保留，避免低顯示記憶體模式每一步都重新計算。當其他節點以 float64 計算時，會得到 float64 值。
`ModelMergeSimple` 等核心節點可以使用合併結果。

儲存節點逐一把張量直接求值為目標型別並寫出。檔頭最後寫入預留空間，檔案完整後才使用最終名稱。

層說明是一個小型前端擴充，同時適用於經典畫布和 Nodes 2.0，且從不攔截指標事件。

### 記錄 ID

`f:` 是檔案 SHA-256 的開頭部分。`m:` 對方式、兩個父 ID 和全部比例取雜湊，`x:` 對父 ID 和修補取雜湊，`s:` 對父 ID
和資料型別取雜湊。相同的步驟得到相同的 ID，因此來自不同檔案的歷史可以乾淨地合併。

`e:` 表示儲存之後權重被其他工具改寫過的檔案，`u:` 表示無法依檔案確認的模型（ID 為隨機值，因此不會與其他模型
混為一談）。

### 發行建置

當原生程式碼變更時，[`build.yml`](.github/workflows/build.yml) 會在任何分支上執行：

| 平台                   | 最佳化                                                      |
| ---------------------- | ----------------------------------------------------------- |
| Linux x86_64 / aarch64 | fat LTO、PGO（在 `manylinux_2_28` 中）、BOLT                |
| macOS                  | fat LTO，Apple Silicon 與 Intel 分別做 PGO 後以 `lipo` 合併 |
| Windows x86_64 / ARM64 | fat LTO、PGO                                                |

BOLT 只支援 Linux 的二進位格式。二進位檔在各自平台測試後，連同 `SHA256SUMS`、`BUILD_INFO.json` 和建置來源證明
一起提交到 `bin/`：

BOLT 會改寫程式標頭，因此建置的最後會還原 `PT_GNU_STACK` 標頭。沒有它，glibc 2.41 及更新版本會拒絕載入該函式庫。Linux 工作在 Ubuntu 26.04 上執行並檢查這一點。

```bash
gh attestation verify bin/linux-x86_64/_anima_merge_core.abi3.so --repo rikunarita/ComfyUI-Anima-Merge-Slerp-Linear
```

Intel Mac 和 Windows on Arm 在 PyPI 上沒有目前版本的 PyTorch，因此只測試核心部分。

### 發佈

當 `main` 上 `pyproject.toml` 的 `version` 變更時，[`publish.yml`](.github/workflows/publish.yml) 會透過 [publish-node-action](https://github.com/Comfy-Org/publish-node-action) 發佈到 Comfy Registry。也可以手動執行；若 `bin/` 比原始碼舊則會停止。需要儲存庫密鑰 `REGISTRY_ACCESS_TOKEN`。

## 授權

[MIT](LICENSE)
