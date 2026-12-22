# 深度デコーダーのチャネル幅比較 / Depth-decoder width comparison

Branch: `2026-12-22-depth-decoder-width-v1`

## 日本語

### 目的

スマートフォン向けに、4段の深度デコーダーを保ちながらチャネル数を減らすと、モデル規模と3つの主要タスクの精度がどう変わるかを調べる。**対照は保存済みの[bbox・高さなし `main-only`](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)**。重み数の減少とスマートフォンでの高速化は別々に確認する。

### 方法

| 構成 | デコーダー4段のチャネル数 | 推論時パラメータ数 | 対照からの減少 |
| --- | --- | ---: | ---: |
| `main-only`対照 | 256・128・64・32 | 5,704,228 | — |
| `width75` | 192・96・48・24 | 4,898,244 | 14.1% |
| `width50` | 128・64・32・16 | 4,293,476 | 24.7% |

- 変更するのは4段の深度デコーダーのチャネル幅のみ。EfficientNet-B0、スキップ接続、畳み込み、stride、入力256×512、出力解像度、深度・信号・物体有無・4点の出力を維持する。bboxとカメラ高さは出力・損失ともになし。
- 共有エンコーダーと信号・4点などのヘッドの初期値を、同じseedの保存済み対照と一致させる。幅を変えた深度デコーダーのみ新しく初期化する。深度損失、欠損値マスク、画像拡張なし、ImVisibleなし、学習順序と最適化は対照に合わせる。
- 共有`final`の同じ分割（train 3,727、valid 528、test 1,074）。各構成・教師条件を100エポック、seed 42／43／44、FP32（TF32無効）、自前画像32枚／更新で学習する。GT／pseudoとraw／canonicalの4条件を指定できる。
- 重みは従来と同じ**検証セットの総合スコア**で選び、最後にテストする。角度は推定4点から2中点を計算して評価する。2～5 mの画素深度RMSE、信号クラス別precision／recall／F1、全距離深度、角度を同条件・同seedの対照と比較する。テスト結果でエポックや幅を選ばない。

### 実行方法

CUDA、共有データ、`teacher-training` Conda環境と、対応する`main-only`の保存済み対照が必要。起動ファイルはGitの共通ディレクトリからメイン作業ツリーを見つけ、共有`.local`に結果を保存する。別のPythonは`SPARSECOMPLETION_PYTHON`、別のデータは`--data-root`で指定できる。**学習開始は利用者が行う。**

```powershell
Set-Location 'C:\Users\user\.codex\worktrees\depth-decoder-width-v1\SparseCompletion_v2'

# 事前確認のみ。学習しない。
.\START_DEPTH_DECODER_WIDTH.cmd --verify --profile width75 --condition gt/raw

# 75%幅のGT/raw: 3 seed × 100エポック。
.\START_DEPTH_DECODER_WIDTH.cmd --profile width75 --condition gt/raw

# 2つの幅、2つの教師条件を続けて実行。
.\START_DEPTH_DECODER_WIDTH.cmd --profile width75 width50 --condition gt/raw pseudo/raw

# 引数なしは2幅×4条件×3 seed＝最大24試行。
.\START_DEPTH_DECODER_WIDTH.cmd
```

同じコマンドを再実行すると中断位置から再開する。完了済みの同条件・同構成は記録を照合して再利用する。各結果は共有`.local/depth_decoder_width_v1/<profile>/<condition>/`の`test_results.csv`・`comparison.csv`・`comparison.json`に保存する。学習後、選定重みのFP32／FP16 TFLite変換には、このブランチで`.\START_TFLITE.cmd --profile width75 --condition gt/raw`を使用できる。変換と実機速度は別途評価する。

### 結果

**未学習。** 2026-12-22時点で、両構成と4教師条件の対照・データ・起動ルートの事前照合、モデルの形状・勾配・初期値の単体テストを完了した。上表のパラメータ数は学習前のモデル定義から計算した値であり、精度や速度の測定値ではない。

### 考察

実測結果待ち。4段の幅だけを変更するため、3段化や深さ方向分離畳み込みとは別に、チャネル数の寄与を評価できる。50%幅で近距離深度や他タスクが悪化する可能性がある。重み数が少なくても端末上で速いとは限らないため、採用判断にはTFLiteと実機での計測が必要。

## English

### Purpose

Test whether narrowing the four-stage depth decoder reduces model size while preserving the three primary tasks for a phone deployment. The matched control is the saved [bbox-free, height-free `main-only`](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1). Parameter reduction and phone latency are separate outcomes.

### Method

- Compare four-stage widths `(256,128,64,32)` (control), `(192,96,48,24)` (`width75`), and `(128,64,32,16)` (`width50`). Inference parameters are 5,704,228, 4,898,244, and 4,293,476 respectively. Keep the encoder, heads, skip connections, operators, input/output sizes, losses, original missing-depth mask, and optimization unchanged.
- Initialize the shared encoder and non-depth heads identically to the same-seed control; only the narrower depth branch receives new weights. Use the same `final` split (3,727/528/1,074), 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, and 32 in-house images per update. Support all GT/pseudo × raw/canonical conditions.
- Select checkpoints using the established validation score, then compare paired seeds on the held-out test. Report point-derived two-midpoint angle MAE, 2–5 m pixel depth RMSE, signal precision/recall/F1 by class, and the other saved metrics. Do not select a width or epoch on test results.

### Usage

Run `START_DEPTH_DECODER_WIDTH.cmd` from this branch's worktree. `--verify` checks the data and matching saved controls without training. `--profile` accepts `width75`, `width50`, or both; `--condition` accepts one or more of the four conditions. Omitting both selects all eight profile-condition pairs (up to 24 seed runs). Rerun the same command to resume. The user starts training manually.

```powershell
.\START_DEPTH_DECODER_WIDTH.cmd --verify --profile width75 --condition gt/raw
.\START_DEPTH_DECODER_WIDTH.cmd --profile width75 --condition gt/raw
.\START_DEPTH_DECODER_WIDTH.cmd --profile width75 width50 --condition gt/raw pseudo/raw
.\START_DEPTH_DECODER_WIDTH.cmd  # both widths and all four conditions
```

Results are written to the shared `.local/depth_decoder_width_v1/<profile>/<condition>/`. After training, `START_TFLITE.cmd --profile width75 --condition gt/raw` can export the selected FP32 and FP16 checkpoints. Phone timing remains a separate measurement.

### Results

**Training pending.** The model parameter counts above were computed from the architecture before training. Data, controls, routing, initialization, forward/backward shapes and gradients passed preflight checks. No accuracy or latency result is claimed.

### Discussion

Pending empirical results. This comparison isolates decoder width while retaining all four stages. The narrower model may lose near-depth or other-task accuracy. Fewer weights alone do not establish a phone speed gain; TFLite and device benchmarks are needed before adoption.
