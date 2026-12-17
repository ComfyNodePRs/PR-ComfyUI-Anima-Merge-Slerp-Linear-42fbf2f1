# ComfyUI Anima Merge (Slerp / Linear)

<p align="center">
  <img alt="ComfyUI Anima Merge (Slerp / Linear)" src="assets/anima-merge-thumbnail.svg" width="860">
</p>

<p align="center">
  <a href="README.md">English</a> | <b>日本語</b> | <a href="README.zh-CN.md">简体中文</a> | <a href="README.zh-TW.md">繁體中文</a>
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

Anima モデルを Slerp または線形補間でマージします。ブロックごとの比率と LLM アダプターの比率を指定できます。
Cosmos Predict 2 2B にも使えます。

## 特長

- **Slerp と線形**を選択可能。28 個のブロック、各エンベッダー、最終層、LLM アダプターを個別のスライダーで調整
- **画面上のレイヤー解説**: スライダーにポインターを合わせると、ノードの横にそのレイヤーの役割を表示
- **高精度**: 重みをモデルファイルから読み込み、CPU 上の float64 で計算して、FP64・FP32・BF16（既定）・FP16 へ一度だけ丸めて保存
- **省メモリ**: マージ時は係数を計算するだけで、保存はテンソルを 1 つずつ処理
- **マージ履歴をファイルに記録**。マージ済みモデル同士のマージを重ねても読める形で残ります
- **ビルドも追加パッケージも不要**: Linux・macOS・Windows 用のバイナリを同梱
- **英語・日本語・簡体字・繁体字**に対応し、ComfyUI の言語設定に従います
- **Intel / AMD の x86_64 は動作検証済み**: ビルドのたびの自動テストと、実際の ComfyUI での確認

## インストール

[comfy-cli](https://github.com/Comfy-Org/comfy-cli) を使う場合:

```bash
comfy node install comfyui-anima-merge-slerp-linear
```

`custom_nodes` にクローンする場合:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/rikunarita/ComfyUI-Anima-Merge-Slerp-Linear
```

ComfyUI を再起動してください。2 つのノードは **model → merging → model specific** にあります。

## 使い方

```text
Load Diffusion Model (A) ─ model1 ┐
                                  ├─ Model Merge Anima ── Model Merge Anima Save
Load Diffusion Model (B) ─ model2 ┘
```

1. 2 つのモデルをつなぎます。どのスライダーも **model1 の割合**です。`1.0` なら model1、`0.0` なら model2 になります。
2. スライダーの初期値は `1.0` です。**先に値を設定してください**。初期値のままでは model1 がそのまま出力されます。
3. 実行すると、`ComfyUI/output/diffusion_models/` にファイルが保存されます。
4. 使うときは `ComfyUI/models/diffusion_models/` に移動します。

保存する前に比率を試したい場合は、出力の `MODEL` をそのままサンプラーにつなげられます。

## ノード

### Model Merge Anima (Slerp / Linear)

| 入力                                              | 内容                                                     |
| ------------------------------------------------- | -------------------------------------------------------- |
| `model1`, `model2`                                | 2 つの Anima モデル（または 2 つの Cosmos Predict 2 2B） |
| `merge_mode`                                      | `slerp` または `linear`                                  |
| `x_embedder.`, `t_embedder.`, `t_embedding_norm.` | 入力とタイムステップのエンベッダー                       |
| `blocks.0.` … `blocks.27.`                        | 28 個の Transformer ブロック                             |
| `final_layer.`                                    | 出力層                                                   |
| `llm_adapter.`                                    | Anima のテキストアダプター（Predict 2 では効果なし）     |

レイヤーのスライダーにポインターを合わせている間と、ドラッグしている間は、ノードの横に解説が表示されます。
解説は**目安であり、効果を保証するものではありません**。`blocks.0.`〜`blocks.27.` の解説は
[crody さんの Anima マージ解説記事](https://note.com/crody/n/n691b389d46d0)（著者の経験に基づくもの）を要約したもので、
それ以外はモデルの構造に基づきます。

**Slerp** は、各重みテンソルの向きを 2 つのモデルの間の弧に沿って回し、大きさは別に補間します。向きの違う重みを
単純に平均すると小さくなりますが、Slerp ではそうなりません。

次のテンソルは弧を考える意味がないため、`slerp` モードでも**線形**でマージします: バイアスなどの 1 次元テンソル、
要素数 64 未満、ほぼ平行または正反対（|cos| > 0.9995）、ほぼゼロ、NaN や Inf を含むもの、および Slerp の結果が
model1 の型や保存する型に収まらないまれな場合。各方式を使ったテンソル数はコンソールに表示されます。

### Model Merge Anima Save

| 入力              | 既定値                         | 内容                                         |
| ----------------- | ------------------------------ | -------------------------------------------- |
| `model`           |                                | 保存するモデル（マージの有無は問いません）   |
| `filename_prefix` | `diffusion_models/anima_merge` | ComfyUI の出力フォルダからの相対パス         |
| `save_dtype`      | `BF16`                         | `FP64`、`FP32`、`BF16`、`FP16`               |
| `record_metadata` | `ON`                           | マージ履歴とワークフローをファイルに書き込む |

| `save_dtype`   | Anima モデルのおよそのサイズ |
| -------------- | ---------------------------- |
| `BF16`, `FP16` | 4 GB                         |
| `FP32`         | 8 GB                         |
| `FP64`         | 17 GB                        |

ComfyUI は読み込み時に環境に合った推論用の型を選ぶため、FP64 や FP32 で保存しても、その精度で推論されるとは限りません。
`FP16` は `BF16` より表せる範囲がかなり狭く、超えた値は FP16 の最大値として保存し、警告します。

> ComfyUI 標準の保存ノードでもマージ結果を保存できますが、model1 の型になり、マージ履歴も警告も書き込まれません。

## 精度

ComfyUI はモデルを読み込むときに重みを変換することがあります（たとえば BF16 を優先する GPU では FP32 が BF16 に
なります）。変換後の重みをマージすると精度が落ちるため、このノードは safetensors ファイルから重みを読みます。
ファイルのテンソルは、読み込み後の型へ変換すると読み込まれたテンソルと完全に一致する場合にだけ使います。

- 保存ノードは、元の重みから float64 で再計算して一度だけ丸めます。そのため、マージを何段重ねても途中で精度は
  失われません。マージ後に追加した LoRA などのパッチも反映されます。
- ファイルと照合できない重み（別のノードがメモリ上で書き換えた、ファイルが差し替えられた、safetensors 以外から
  読み込んだ場合）は、メモリ上の値を使います。コンソールに表示し、保存ファイルにも警告を記録します。
- **別の**ノードが混ぜ込む分（標準マージノードの 2 つ目のモデルなど）は、ComfyUI がメモリに持っている値を使います。
- サンプラーで試すときの重みは model1 の型です。正確な結果は保存したファイルです。

## マージ履歴

`record_metadata` が ON のとき、ファイルの safetensors メタデータに作り方が記録されます。各モデルファイルと各操作には
内容から決まる ID が付くので、マージ済みモデル同士をマージすると履歴が統合され、共通の祖先は 1 回だけ現れます。
履歴の文章は英語です。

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

| メタデータのキー          | 内容                                                       |
| ------------------------- | ---------------------------------------------------------- |
| `anima_merge.history`     | 上の文章                                                   |
| `anima_merge.record`      | 同じ記録の JSON 版                                         |
| `anima_merge.data_sha256` | 重みのハッシュ。別のツールによる書き換えを検出します       |
| `anima_merge.warnings`    | NaN や Inf、上限に丸めた値、ファイルと照合できなかった重み |

記録するのはファイル名だけで、フォルダのパスは記録しません。スイッチを OFF にすると、履歴・ワークフロー・プロンプトは
書き込みませんが、警告は書き込みます。

履歴からは分からないこと: LoRA の名前（変更されたテンソル数と、パッチが違えば異なる ID のみ）、ファイルパスを持たない
ローダーで読み込んだモデルの出所、メタデータを削除するツールが消した内容。

## NaN と Inf

NaN や Inf を含むモデルも**そのままマージします**。該当する値は NaN や Inf のままになり、コンソールに対象テンソルを表示し、
保存ファイルに警告を記録します。スライダーが `0.0` または `1.0` の場合はその側をそのままコピーするため、反対側の NaN や
Inf は混ざりません。

## 対応範囲

- Anima 同士、または Cosmos Predict 2 2B 同士（28 ブロック）。
- モデルのクラス、重みの名前、形状が完全に一致する必要があります。一致しない場合は、違いを示すエラーで停止します。
  Anima と Predict 2 の組み合わせや 14B モデルも対象外です。
- FP32・FP16・BF16・FP8（ComfyUI の量子化形式を含む）は自由に組み合わせられます。GGUF のように独自形式で重みを持つ
  ローダーは未検証です。
- 対象は拡散モデルの重みだけです。テキストエンコーダーと VAE は変更しません。
- Linux は glibc 2.28 以降、macOS は 11 以降。Python は 3.12〜3.15（3.15 のフリースレッド版を含む）。マージはすべて
  CPU で行います。
- ノード名、スライダー名、ログ、エラー、ファイルのメタデータは英語です。

### 動作検証の状況

| プラットフォーム                         | 検証方法                                                                               |
| ---------------------------------------- | -------------------------------------------------------------------------------------- |
| **Intel / AMD x86_64**（Linux、Windows） | **検証済み**: ビルドのたびに ComfyUI を使った全テストを実行し、実際の ComfyUI でも確認 |
| Linux aarch64、Apple Silicon             | ビルドのたびに ComfyUI を使った全テストを実行                                          |
| Intel Mac、Windows ARM64                 | Rust コアのみ（PyPI に現行の PyTorch がないため）                                      |

## ソースからのビルド

Rust のコードを変更する場合にだけ必要です。[Rust](https://rustup.rs/) と Python 3.12 以降を用意してください。

```bash
rustup component add llvm-tools-preview                 # for profile-guided optimisation
python scripts/build_native.py                          # writes bin/<platform>/
python scripts/build_native.py --python-t python3.15t   # also the free-threaded binary
```

Linux では BOLT も実行します（`apt install bolt-23`。省く場合は `--no-bolt`）。

```bash
python -m pytest tests                                 # core tests
COMFYUI_PATH=/path/to/ComfyUI python -m pytest tests   # plus the node tests
```

## 技術設計

### 構成

| パス                | 役割                                                                  |
| ------------------- | --------------------------------------------------------------------- |
| `rust/core`         | 型変換、統計量、係数、評価（Python に依存しない）                     |
| `rust/py`           | PyO3 バインディング（3.12 以降は `abi3`、フリースレッド版は `abi3t`） |
| `nodes.py`          | 2 つのノードと互換性チェック                                          |
| `tensors.py`        | 元テンソルの線形結合としての重み、ComfyUI 用パッチ                    |
| `originals.py`      | 元ファイルの重みの読み込みと照合                                      |
| `history.py`        | マージ記録                                                            |
| `writer.py`         | ストリーミング型の safetensors 書き込み                               |
| `native.py`         | `bin/` から使用するバイナリを選択                                     |
| `web/js`, `locales` | レイヤー解説と翻訳                                                    |

テンソルは CPU メモリ上のバッファとしてコピーせずに Rust へ渡し、計算中は GIL を解放します。

### 重みは式として扱う

マージした重みは `Σ 係数 × 元テンソル` として保持します。2 つの式のマージも同じ形の和になり、係数を掛けて、同じ元テンソルは
足し合わせます。そのため、何段重ねても元の値から直接計算し、丸めは最後の一度だけです。

元テンソルには、モデルファイルのテンソル（メモリマップ）を使います。メモリ上の値と同じバイト列の場合や、照合できない場合は
メモリ上のテンソルを使います。量子化された重みは float64 で復元します。別のノードがパッチを当てた重み（LoRA）は float64 で
評価し、パッチも float64 で適用します。

### マージの数式

`r` を model1 の割合とします。

- **線形:** `out = r·a + (1−r)·b`
- **Slerp:** `θ = acos(a·b / |a||b|)`、`q = |b| / |a|` として
  `c1 = sin(rθ)/sin θ · (r + (1−r)q)`、`c2 = sin((1−r)θ)/sin θ · (r/q + (1−r))`、`out = c1·a + c2·b`。
  向きは弧に沿って移動し、ノルムは `r|a| + (1−r)|b|` になります。

`b` の符号は反転しません。`v` と `−v` は別の重みだからです。ノルムは 2 の累乗でスケーリングして計算するため、
オーバーフローもアンダーフローも起きません。

### 数値の扱い

- 対応するすべての型は、損失なく float64 に変換できます。
- 型を落とすのは一度だけで、最近接偶数丸めです。BF16 と FP16 は奇数丸めの float32 を経由し、
  float64 → float32 → 16 ビットの二重丸めを避けます。
- 保存先の型に収まらない有限値は、Inf ではなく最大の有限値にします。
- 比率 0 と 1 はコピーなので、`0 × Inf` は発生しません。
- 処理は固定サイズに分割し、和は固定の順序で足します。積和融合命令（FMA）は使わないため、結果はスレッド数や命令セットに
  依存しません。x86_64 では AVX2 版と AVX-512 版を実行時に選択します。

### ComfyUI との統合

マージノードは、遅延評価の重みアダプターをパッチとして持つ model1 の複製を返します。マージした重みは ComfyUI が必要とした
ときにだけ（model1 の型で）作り、低 VRAM でのパッチ適用がステップごとに再計算しないよう保持します。別のノードが float64 で
計算する場合は、float64 の値を渡します。`ModelMergeSimple` などの標準ノードにもつなげられます。

保存ノードは、テンソルを 1 つずつ保存先の型へ直接評価して書き出します。ヘッダーは確保しておいた領域に最後に書き込み、
ファイルは完成してから正式な名前になります。

レイヤー解説は小さなフロントエンド拡張で、従来の表示と Nodes 2.0 の両方で動作し、ポインター操作を妨げません。

### 記録の ID

`f:` はファイルの SHA-256 の先頭部分です。`m:` は方式・両方の親 ID・全比率、`x:` は親 ID とパッチ、`s:` は親 ID と型の
ハッシュです。同じ操作には同じ ID が付くため、別々のファイルの履歴がきれいに統合されます。

`e:` は保存後に別のツールが重みを書き換えたファイル、`u:` はファイルから特定できなかったモデルです（ID は乱数なので、
別のモデルと同一視されることはありません）。

### 配布用ビルド

[`build.yml`](.github/workflows/build.yml) は、ネイティブ部分のソースが変わると、どのブランチでも実行されます。

| プラットフォーム       | 最適化                                                          |
| ---------------------- | --------------------------------------------------------------- |
| Linux x86_64 / aarch64 | fat LTO、PGO（`manylinux_2_28` 内）、BOLT                       |
| macOS                  | fat LTO、Apple Silicon と Intel それぞれで PGO し `lipo` で結合 |
| Windows x86_64 / ARM64 | fat LTO、PGO                                                    |

BOLT は Linux のバイナリ形式にのみ対応します。バイナリは各プラットフォームでテストしたうえで、`SHA256SUMS`、
`BUILD_INFO.json`、ビルド来歴の証明とともに `bin/` にコミットされます。

BOLT はプログラムヘッダーを書き換えるため、ビルドの最後に `PT_GNU_STACK` ヘッダーを復元します。これがないと glibc 2.41 以降ではライブラリを読み込めません。Linux のジョブは Ubuntu 26.04 で実行し、これを検査します。

```bash
gh attestation verify bin/linux-x86_64/_anima_merge_core.abi3.so --repo rikunarita/ComfyUI-Anima-Merge-Slerp-Linear
```

Intel Mac と Windows on Arm は、PyPI に現行の PyTorch がないため、コア部分のみをテストしています。

### 公開

`main` で `pyproject.toml` の `version` が変わると、[`publish.yml`](.github/workflows/publish.yml) が [publish-node-action](https://github.com/Comfy-Org/publish-node-action) で Comfy Registry に公開します。手動でも実行でき、`bin/` がソースより古い場合は停止します。リポジトリのシークレット `REGISTRY_ACCESS_TOKEN` が必要です。

## ライセンス

[MIT](LICENSE)
