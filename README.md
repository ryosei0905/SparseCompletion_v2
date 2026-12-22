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

同じコマンドを再実行すると中断位置から再開する。完了済みの同条件・同構成は記録を照合して再利用する。各結果は共有`.local/depth_decoder_width_v1/<profile>/<condition>/`の`test_results.csv`・`comparison.csv`・`comparison.json`に保存する。選定重みのFP32／FP16 TFLite変換は、共有`.local`を指定して実行する。実機速度は別途評価する。

```powershell
.\START_TFLITE.cmd --local 'C:\Users\user\src\py\my\SparseCompletion_v2\.local' --profile width75 --condition gt/raw
```

### 結果

**`width75`のGT/rawのみ学習・評価完了。** seed 42／43／44を各100エポック実行し、検証で選ばれたepochは74／69／61。対照の選定epochは72／69／79。同じ自前test 1,074枚を使った3 seed平均を示す。

| 指標 | `main-only`対照 | `width75` | 変化 |
| --- | ---: | ---: | ---: |
| 2中点角度MAE (°) ↓ | 13.534 | 14.672 | +1.138 |
| 短い中心線を除いた角度MAE (°) ↓ | 11.885 | 12.857 | +0.972 |
| 2～5 mの画素深度RMSE (m) ↓ | 0.7453 | 0.7330 | −0.0124 |
| 全距離の画素深度RMSE (m) ↓ | 2.7648 | 2.7616 | −0.0033 |
| 信号macro F1 ↑ | 0.9057 | 0.9077 | +0.0020 |
| Green P / R / F1 ↑ | 0.9268 / 0.7857 / 0.8487 | 0.8997 / 0.8413 / 0.8689 | −0.0271 / +0.0556 / +0.0203 |
| Red P / R / F1 ↑ | 0.9320 / 0.8354 / 0.8809 | 0.9559 / 0.7942 / 0.8671 | +0.0239 / −0.0412 / −0.0138 |
| No-Light P / R / F1 ↑ | 0.9800 / 0.9951 / 0.9875 | 0.9786 / 0.9954 / 0.9870 | −0.0013 / +0.0004 / −0.0005 |

| seed | 角度MAE: 対照→`width75` (°) | 2～5 m RMSE: 対照→`width75` (m) | 信号macro F1: 対照→`width75` |
| --- | ---: | ---: | ---: |
| 42 | 12.607→14.691 | 0.7370→0.7629 | 0.9039→0.9015 |
| 43 | 14.185→14.323 | 0.7519→0.7251 | 0.9025→0.8994 |
| 44 | 13.810→15.003 | 0.7471→0.7109 | 0.9107→0.9221 |

各seedの検証記録とエポック重みは100個ずつ保存されている。対照・新構成の選定重みはSHA-256照合を通過した。[seed別比較](reports/depth_decoder_width_v1/width75/gt_raw/comparison.csv)・[集計](reports/depth_decoder_width_v1/width75/gt_raw/comparison.json)・[新構成のテスト結果](reports/depth_decoder_width_v1/width75/gt_raw/test_results.csv)。`width50`とGT/raw以外の3教師条件は未学習。

`width75`のTFLiteは3 seedともFP32／FP16へ変換し、各3枚の検証画像で動作確認した。FP32は21.77→18.69 MiB、FP16は10.95→9.41 MiB（対照→新構成、各seed同じ容量）。ただしFP16の深度出力は、各seedの3枚で最大となる画像内P99のPyTorchとの差が0.082～0.114 mで、変換チェックの警告基準を3 seedとも超えた。これは**3枚の検証画像による変換確認**であり、FP16の全テスト精度やスマートフォン速度は未測定。[変換報告](reports/depth_decoder_width_v1/width75/gt_raw/tflite_seed42_report.json)。

### 考察

`width75`はパラメータ数とTFLite容量を約14%減らしたが、2中点角度MAEは平均1.14°増え、**3 seedすべてで悪化**した。近距離深度の改善は平均1.24 cmで、seed 42では悪化した。信号macro F1はほぼ同等だが、Green再現率の向上とRed再現率の低下が同時に生じた。したがって、角度を重視する現状では`width75`を採用しない。`width50`の結果、FP16の全テスト、実機速度はまだ不明であり、それらの改善を予測結果として扱わない。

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

Results are written to the shared `.local/depth_decoder_width_v1/<profile>/<condition>/`. For FP32/FP16 export, pass the shared directory explicitly: `START_TFLITE.cmd --local C:\Users\user\src\py\my\SparseCompletion_v2\.local --profile width75 --condition gt/raw`. Phone timing remains a separate measurement.

### Results

**Only `width75` GT/raw has completed training and evaluation.** Seeds 42/43/44 each finished 100 epochs. Validation selected epochs 74/69/61 (control: 72/69/79). The same 1,074 in-house test images were used. Three-seed means: two-midpoint angle MAE 13.534°→14.672°; 2–5 m pixel depth RMSE 0.7453→0.7330 m; all-range pixel RMSE 2.7648→2.7616 m; signal macro F1 0.9057→0.9077. Green recall rose from 0.7857 to 0.8413, while Red recall fell from 0.8354 to 0.7942. The [per-seed table](reports/depth_decoder_width_v1/width75/gt_raw/comparison.csv) contains all saved metrics. Selected control and candidate checkpoint hashes passed verification. `width50` and the other three teacher conditions are untrained.

All three selected `width75` checkpoints converted to FP32 and FP16 TFLite. Sizes fell from 21.77 to 18.69 MiB (FP32) and 10.95 to 9.41 MiB (FP16). Across three validation images per seed, the largest image-wise P99 FP16 depth difference from PyTorch was 0.082–0.114 m and triggered the conversion drift flag in all seeds. Full-test FP16 accuracy and phone latency have not been measured.

### Discussion

The narrower decoder cut parameters and TFLite size by about 14%, but the point-derived angle MAE worsened by 1.14° on average and in every seed. Near-depth RMSE improved by 1.24 cm on average, with seed 42 regressing. Signal macro F1 was nearly unchanged; the gain in Green recall came with lower Red recall. Do not adopt `width75` when crosswalk angle is a primary target. No conclusion is available for `width50`, full-test FP16 accuracy, or phone latency.
