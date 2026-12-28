# 2026-12-28-multitask-gradnorm-v1

## 日本語

### 目的

深度・横断歩道・信号の勾配の大きさが偏る影響を検証する。

### 方法

共有エンコーダーの勾配ノルムを用い、3タスク群の学習速度が近づくように重みを更新する。検出開始前の深度単独学習は対照と同じ。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `gradnorm` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/multitask_gradnorm_v1/gradnorm/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 72/90/54。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 17.9326 | 14.1850 → 16.9167 | 13.8100 → 18.2694 | 13.5340 → 17.7062 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7219 | 0.7519 → 0.7463 | 0.7471 → 0.6996 | 0.7453 → 0.7226 |
| Macro F1 | 0.9039 → 0.7238 | 0.9025 → 0.7051 | 0.9107 → 0.7341 | 0.9057 → 0.7210 |
| No-Light precision | 0.9833 → 0.9648 | 0.9783 → 0.9648 | 0.9783 → 0.9612 | 0.9800 → 0.9636 |
| No-Light recall | 0.9916 → 0.9800 | 0.9968 → 0.9800 | 0.9968 → 0.9905 | 0.9951 → 0.9835 |
| No-Light f1 | 0.9874 → 0.9724 | 0.9875 → 0.9724 | 0.9875 → 0.9757 | 0.9875 → 0.9735 |
| Green precision | 0.9000 → 0.5333 | 0.9375 → 0.4571 | 0.9429 → 0.6667 | 0.9268 → 0.5524 |
| Green recall | 0.8571 → 0.3810 | 0.7143 → 0.3810 | 0.7857 → 0.3810 | 0.7857 → 0.3810 |
| Green f1 | 0.8780 → 0.4444 | 0.8108 → 0.4156 | 0.8571 → 0.4848 | 0.8487 → 0.4483 |
| Red precision | 0.8800 → 0.7692 | 0.9589 → 0.7671 | 0.9571 → 0.8000 | 0.9320 → 0.7788 |
| Red recall | 0.8148 → 0.7407 | 0.8642 → 0.6914 | 0.8272 → 0.6914 | 0.8354 → 0.7078 |
| Red f1 | 0.8462 → 0.7547 | 0.9091 → 0.7273 | 0.8874 → 0.7417 | 0.8809 → 0.7412 |
| Red → Green | 1 → 2 | 1 → 6 | 1 → 4 | 1.00 → 4.00 |
| No-Light → Green | 3 → 12 | 1 → 13 | 1 → 4 | 1.67 → 9.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 17.7062 | 17.7062 | 17.6991 |
| 2–5 m depth RMSE (m) | 0.7226 | 0.7226 | 0.7227 |
| Macro F1 | 0.7210 | 0.7210 | 0.7181 |
| No-Light precision | 0.9636 | 0.9636 | 0.9630 |
| No-Light recall | 0.9835 | 0.9835 | 0.9839 |
| No-Light f1 | 0.9735 | 0.9735 | 0.9733 |
| Green precision | 0.5524 | 0.5524 | 0.5537 |
| Green recall | 0.3810 | 0.3810 | 0.3730 |
| Green f1 | 0.4483 | 0.4483 | 0.4426 |
| Red precision | 0.7788 | 0.7788 | 0.7778 |
| Red recall | 0.7078 | 0.7078 | 0.7037 |
| Red f1 | 0.7412 | 0.7412 | 0.7384 |
| Red → Green | 4.0000 | 4.0000 | 4.0000 |
| No-Light → Green | 9.6667 | 9.6667 | 9.3333 |
| Red → Green (sum) | 12 | 12 | 12 |
| No-Light → Green (sum) | 29 | 29 | 28 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000788 | 0.145240 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

| Model | Parameters | seed 42 (s) | seed 43 (s) | seed 44 (s) | Total epoch time (s) |
|---|---:|---:|---:|---:|---:|
| main-only | 5,704,228 | 3393.8 | 3429.9 | 3446.8 | 10270.5 |
| multitask-gradnorm-v1 | 5,704,228 | 5875.5 | 6063.4 | 5881.8 | 17820.7 |

パラメータ数は保存設定とモデル定義からCPU上で再構成して計数（bufferを除外）。時間は学習・検証ログの各エポック所要時間の合計であり、全処理の実時間ではない。

### 考察
Macro F1 0.9057 → 0.7210; angle MAE 13.5340 → 17.7062°; 2–5 m RMSE 0.7453 → 0.7226 m; Green precision 0.9268 → 0.5524, recall 0.7857 → 0.3810; Red→Green 3→12, No-Light→Green 5→29 (total 8→41). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習・評価はexit 0で終了した。

学習・検証のログ時間はmain-onlyの1.74倍、パラメータ差は+0。

## English

### Purpose

Test whether unequal depth, crosswalk, and signal gradients hamper learning.

### Method

Measure gradients at the shared encoder and adapt three task-group weights toward similar training rates. Keep the initial depth-only phase unchanged.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `gradnorm` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/multitask_gradnorm_v1/gradnorm/<condition>/`. Each seed runs 100 epochs per condition.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 72/90/54; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 17.9326 | 14.1850 → 16.9167 | 13.8100 → 18.2694 | 13.5340 → 17.7062 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7219 | 0.7519 → 0.7463 | 0.7471 → 0.6996 | 0.7453 → 0.7226 |
| Macro F1 | 0.9039 → 0.7238 | 0.9025 → 0.7051 | 0.9107 → 0.7341 | 0.9057 → 0.7210 |
| No-Light precision | 0.9833 → 0.9648 | 0.9783 → 0.9648 | 0.9783 → 0.9612 | 0.9800 → 0.9636 |
| No-Light recall | 0.9916 → 0.9800 | 0.9968 → 0.9800 | 0.9968 → 0.9905 | 0.9951 → 0.9835 |
| No-Light f1 | 0.9874 → 0.9724 | 0.9875 → 0.9724 | 0.9875 → 0.9757 | 0.9875 → 0.9735 |
| Green precision | 0.9000 → 0.5333 | 0.9375 → 0.4571 | 0.9429 → 0.6667 | 0.9268 → 0.5524 |
| Green recall | 0.8571 → 0.3810 | 0.7143 → 0.3810 | 0.7857 → 0.3810 | 0.7857 → 0.3810 |
| Green f1 | 0.8780 → 0.4444 | 0.8108 → 0.4156 | 0.8571 → 0.4848 | 0.8487 → 0.4483 |
| Red precision | 0.8800 → 0.7692 | 0.9589 → 0.7671 | 0.9571 → 0.8000 | 0.9320 → 0.7788 |
| Red recall | 0.8148 → 0.7407 | 0.8642 → 0.6914 | 0.8272 → 0.6914 | 0.8354 → 0.7078 |
| Red f1 | 0.8462 → 0.7547 | 0.9091 → 0.7273 | 0.8874 → 0.7417 | 0.8809 → 0.7412 |
| Red → Green | 1 → 2 | 1 → 6 | 1 → 4 | 1.00 → 4.00 |
| No-Light → Green | 3 → 12 | 1 → 13 | 1 → 4 | 1.67 → 9.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 17.7062 | 17.7062 | 17.6991 |
| 2–5 m depth RMSE (m) | 0.7226 | 0.7226 | 0.7227 |
| Macro F1 | 0.7210 | 0.7210 | 0.7181 |
| No-Light precision | 0.9636 | 0.9636 | 0.9630 |
| No-Light recall | 0.9835 | 0.9835 | 0.9839 |
| No-Light f1 | 0.9735 | 0.9735 | 0.9733 |
| Green precision | 0.5524 | 0.5524 | 0.5537 |
| Green recall | 0.3810 | 0.3810 | 0.3730 |
| Green f1 | 0.4483 | 0.4483 | 0.4426 |
| Red precision | 0.7788 | 0.7788 | 0.7778 |
| Red recall | 0.7078 | 0.7078 | 0.7037 |
| Red f1 | 0.7412 | 0.7412 | 0.7384 |
| Red → Green | 4.0000 | 4.0000 | 4.0000 |
| No-Light → Green | 9.6667 | 9.6667 | 9.3333 |
| Red → Green (sum) | 12 | 12 | 12 |
| No-Light → Green (sum) | 29 | 29 | 28 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000788 | 0.145240 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

| Model | Parameters | seed 42 (s) | seed 43 (s) | seed 44 (s) | Total epoch time (s) |
|---|---:|---:|---:|---:|---:|
| main-only | 5,704,228 | 3393.8 | 3429.9 | 3446.8 | 10270.5 |
| multitask-gradnorm-v1 | 5,704,228 | 5875.5 | 6063.4 | 5881.8 | 17820.7 |

Parameter counts are reconstructed from the saved configuration and the branch model constructor on CPU, excluding buffers. Epoch times sum saved training/validation log durations, not complete wall-clock time.

### Discussion
Macro F1 0.9057 → 0.7210; angle MAE 13.5340 → 17.7062°; 2–5 m RMSE 0.7453 → 0.7226 m; Green precision 0.9268 → 0.5524, recall 0.7857 → 0.3810; Red→Green 3→12, No-Light→Green 5→29 (total 8→41). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: Training and evaluation returned exit 0.

Logged epoch time ratio: 1.74x versus main-only; parameter difference +0.

Related work / 関連研究: https://proceedings.mlr.press/v80/chen18a.html
