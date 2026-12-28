# 2026-12-28-multitask-famo-v1

## 日本語

### 目的

勾配をタスク別に計算せず、損失改善量から学習の偏りを調整できるか検証する。

### 方法

深度・横断歩道・信号の3タスク損失をFAMOで重み付けし、更新前後の損失変化から重みを更新する。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `famo` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/multitask_famo_v1/famo/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 56/93/97。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 17.2621 | 14.1850 → 16.0303 | 13.8100 → 14.3517 | 13.5340 → 15.8814 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.8574 | 0.7519 → 0.7998 | 0.7471 → 0.8027 | 0.7453 → 0.8200 |
| Macro F1 | 0.9039 → 0.9312 | 0.9025 → 0.9412 | 0.9107 → 0.9244 | 0.9057 → 0.9323 |
| No-Light precision | 0.9833 → 0.9834 | 0.9783 → 0.9875 | 0.9783 → 0.9813 | 0.9800 → 0.9840 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9968 | 0.9968 → 0.9926 | 0.9951 → 0.9944 |
| No-Light f1 | 0.9874 → 0.9885 | 0.9875 → 0.9922 | 0.9875 → 0.9869 | 0.9875 → 0.9892 |
| Green precision | 0.9000 → 0.9231 | 0.9375 → 0.9250 | 0.9429 → 0.9024 | 0.9268 → 0.9168 |
| Green recall | 0.8571 → 0.8571 | 0.7143 → 0.8810 | 0.7857 → 0.8810 | 0.7857 → 0.8730 |
| Green f1 | 0.8780 → 0.8889 | 0.8108 → 0.9024 | 0.8571 → 0.8916 | 0.8487 → 0.8943 |
| Red precision | 0.8800 → 0.9595 | 0.9589 → 0.9730 | 0.9571 → 0.9577 | 0.9320 → 0.9634 |
| Red recall | 0.8148 → 0.8765 | 0.8642 → 0.8889 | 0.8272 → 0.8395 | 0.8354 → 0.8683 |
| Red f1 | 0.8462 → 0.9161 | 0.9091 → 0.9290 | 0.8874 → 0.8947 | 0.8809 → 0.9133 |
| Red → Green | 1 → 0 | 1 → 2 | 1 → 0 | 1.00 → 0.67 |
| No-Light → Green | 3 → 3 | 1 → 1 | 1 → 4 | 1.67 → 2.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 15.8814 | 15.8814 | 15.8866 |
| 2–5 m depth RMSE (m) | 0.8200 | 0.8200 | 0.8198 |
| Macro F1 | 0.9323 | 0.9323 | 0.9323 |
| No-Light precision | 0.9840 | 0.9840 | 0.9840 |
| No-Light recall | 0.9944 | 0.9944 | 0.9944 |
| No-Light f1 | 0.9892 | 0.9892 | 0.9892 |
| Green precision | 0.9168 | 0.9168 | 0.9168 |
| Green recall | 0.8730 | 0.8730 | 0.8730 |
| Green f1 | 0.8943 | 0.8943 | 0.8943 |
| Red precision | 0.9634 | 0.9634 | 0.9634 |
| Red recall | 0.8683 | 0.8683 | 0.8683 |
| Red f1 | 0.9133 | 0.9133 | 0.9133 |
| Red → Green | 0.6667 | 0.6667 | 0.6667 |
| No-Light → Green | 2.6667 | 2.6667 | 2.6667 |
| Red → Green (sum) | 2 | 2 | 2 |
| No-Light → Green (sum) | 8 | 8 | 8 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001026 | 0.099491 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

| Model | Parameters | seed 42 (s) | seed 43 (s) | seed 44 (s) | Total epoch time (s) |
|---|---:|---:|---:|---:|---:|
| main-only | 5,704,228 | 3393.8 | 3429.9 | 3446.8 | 10270.5 |
| multitask-famo-v1 | 5,704,228 | 3923.2 | 3931.9 | 3926.2 | 11781.3 |

パラメータ数は保存設定とモデル定義からCPU上で再構成して計数（bufferを除外）。時間は学習・検証ログの各エポック所要時間の合計であり、全処理の実時間ではない。

### 考察
Macro F1 0.9057 → 0.9323; angle MAE 13.5340 → 15.8814°; 2–5 m RMSE 0.7453 → 0.8200 m; Green precision 0.9268 → 0.9168, recall 0.7857 → 0.8730; Red→Green 3→2, No-Light→Green 5→8 (total 8→10). 信号F1は改善、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習・評価はexit 0で終了した。

学習・検証のログ時間はmain-onlyの1.15倍、パラメータ差は+0。

## English

### Purpose

Test loss-change-based balancing without per-task gradient computation.

### Method

Apply FAMO to depth, crosswalk, and signal losses and update the task logits from before/after loss changes.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `famo` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/multitask_famo_v1/famo/<condition>/`. Each seed runs 100 epochs per condition.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 56/93/97; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 17.2621 | 14.1850 → 16.0303 | 13.8100 → 14.3517 | 13.5340 → 15.8814 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.8574 | 0.7519 → 0.7998 | 0.7471 → 0.8027 | 0.7453 → 0.8200 |
| Macro F1 | 0.9039 → 0.9312 | 0.9025 → 0.9412 | 0.9107 → 0.9244 | 0.9057 → 0.9323 |
| No-Light precision | 0.9833 → 0.9834 | 0.9783 → 0.9875 | 0.9783 → 0.9813 | 0.9800 → 0.9840 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9968 | 0.9968 → 0.9926 | 0.9951 → 0.9944 |
| No-Light f1 | 0.9874 → 0.9885 | 0.9875 → 0.9922 | 0.9875 → 0.9869 | 0.9875 → 0.9892 |
| Green precision | 0.9000 → 0.9231 | 0.9375 → 0.9250 | 0.9429 → 0.9024 | 0.9268 → 0.9168 |
| Green recall | 0.8571 → 0.8571 | 0.7143 → 0.8810 | 0.7857 → 0.8810 | 0.7857 → 0.8730 |
| Green f1 | 0.8780 → 0.8889 | 0.8108 → 0.9024 | 0.8571 → 0.8916 | 0.8487 → 0.8943 |
| Red precision | 0.8800 → 0.9595 | 0.9589 → 0.9730 | 0.9571 → 0.9577 | 0.9320 → 0.9634 |
| Red recall | 0.8148 → 0.8765 | 0.8642 → 0.8889 | 0.8272 → 0.8395 | 0.8354 → 0.8683 |
| Red f1 | 0.8462 → 0.9161 | 0.9091 → 0.9290 | 0.8874 → 0.8947 | 0.8809 → 0.9133 |
| Red → Green | 1 → 0 | 1 → 2 | 1 → 0 | 1.00 → 0.67 |
| No-Light → Green | 3 → 3 | 1 → 1 | 1 → 4 | 1.67 → 2.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 15.8814 | 15.8814 | 15.8866 |
| 2–5 m depth RMSE (m) | 0.8200 | 0.8200 | 0.8198 |
| Macro F1 | 0.9323 | 0.9323 | 0.9323 |
| No-Light precision | 0.9840 | 0.9840 | 0.9840 |
| No-Light recall | 0.9944 | 0.9944 | 0.9944 |
| No-Light f1 | 0.9892 | 0.9892 | 0.9892 |
| Green precision | 0.9168 | 0.9168 | 0.9168 |
| Green recall | 0.8730 | 0.8730 | 0.8730 |
| Green f1 | 0.8943 | 0.8943 | 0.8943 |
| Red precision | 0.9634 | 0.9634 | 0.9634 |
| Red recall | 0.8683 | 0.8683 | 0.8683 |
| Red f1 | 0.9133 | 0.9133 | 0.9133 |
| Red → Green | 0.6667 | 0.6667 | 0.6667 |
| No-Light → Green | 2.6667 | 2.6667 | 2.6667 |
| Red → Green (sum) | 2 | 2 | 2 |
| No-Light → Green (sum) | 8 | 8 | 8 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001026 | 0.099491 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

| Model | Parameters | seed 42 (s) | seed 43 (s) | seed 44 (s) | Total epoch time (s) |
|---|---:|---:|---:|---:|---:|
| main-only | 5,704,228 | 3393.8 | 3429.9 | 3446.8 | 10270.5 |
| multitask-famo-v1 | 5,704,228 | 3923.2 | 3931.9 | 3926.2 | 11781.3 |

Parameter counts are reconstructed from the saved configuration and the branch model constructor on CPU, excluding buffers. Epoch times sum saved training/validation log durations, not complete wall-clock time.

### Discussion
Macro F1 0.9057 → 0.9323; angle MAE 13.5340 → 15.8814°; 2–5 m RMSE 0.7453 → 0.8200 m; Green precision 0.9268 → 0.9168, recall 0.7857 → 0.8730; Red→Green 3→2, No-Light→Green 5→8 (total 8→10). Macro F1 improved, angle MAE worsened, depth worsened. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: Training and evaluation returned exit 0.

Logged epoch time ratio: 1.15x versus main-only; parameter difference +0.

Related work / 関連研究: https://github.com/Cranial-XIX/FAMO
