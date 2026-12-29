# 2026-12-28-signal-separate-projection-v1

## 日本語

### 目的

信号と横断歩道が同じ最終特徴変換を共有する制約の影響を測る。

### 方法

エンコーダー最終特徴の全体平均から、信号専用の256次元全結合層を追加する。深度デコーダー、横断歩道ヘッド、損失、データは対照と同じ。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `separate-signal-projection` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/signal_separate_projection_v1/separate-signal-projection/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 57/72/73。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.9980 | 14.1850 → 14.2972 | 13.8100 → 12.9367 | 13.5340 → 14.0773 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7347 | 0.7519 → 0.7366 | 0.7471 → 0.7725 | 0.7453 → 0.7480 |
| Macro F1 | 0.9039 → 0.9053 | 0.9025 → 0.9068 | 0.9107 → 0.8982 | 0.9057 → 0.9034 |
| No-Light precision | 0.9833 → 0.9823 | 0.9783 → 0.9823 | 0.9783 → 0.9743 | 0.9800 → 0.9796 |
| No-Light recall | 0.9916 → 0.9905 | 0.9968 → 0.9937 | 0.9968 → 0.9968 | 0.9951 → 0.9937 |
| No-Light f1 | 0.9874 → 0.9864 | 0.9875 → 0.9880 | 0.9875 → 0.9854 | 0.9875 → 0.9866 |
| Green precision | 0.9000 → 0.8333 | 0.9375 → 0.9189 | 0.9429 → 0.9167 | 0.9268 → 0.8896 |
| Green recall | 0.8571 → 0.8333 | 0.7143 → 0.8095 | 0.7857 → 0.7857 | 0.7857 → 0.8095 |
| Green f1 | 0.8780 → 0.8333 | 0.8108 → 0.8608 | 0.8571 → 0.8462 | 0.8487 → 0.8467 |
| Red precision | 0.8800 → 0.9452 | 0.9589 → 0.9067 | 0.9571 → 0.9692 | 0.9320 → 0.9404 |
| Red recall | 0.8148 → 0.8519 | 0.8642 → 0.8395 | 0.8272 → 0.7778 | 0.8354 → 0.8230 |
| Red f1 | 0.8462 → 0.8961 | 0.9091 → 0.8718 | 0.8874 → 0.8630 | 0.8809 → 0.8770 |
| Red → Green | 1 → 2 | 1 → 1 | 1 → 1 | 1.00 → 1.33 |
| No-Light → Green | 3 → 5 | 1 → 2 | 1 → 2 | 1.67 → 3.00 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.0773 | 14.0773 | 14.0842 |
| 2–5 m depth RMSE (m) | 0.7480 | 0.7480 | 0.7479 |
| Macro F1 | 0.9034 | 0.9034 | 0.9056 |
| No-Light precision | 0.9796 | 0.9796 | 0.9796 |
| No-Light recall | 0.9937 | 0.9937 | 0.9937 |
| No-Light f1 | 0.9866 | 0.9866 | 0.9866 |
| Green precision | 0.8896 | 0.8896 | 0.8904 |
| Green recall | 0.8095 | 0.8095 | 0.8175 |
| Green f1 | 0.8467 | 0.8467 | 0.8515 |
| Red precision | 0.9404 | 0.9404 | 0.9445 |
| Red recall | 0.8230 | 0.8230 | 0.8230 |
| Red f1 | 0.8770 | 0.8770 | 0.8788 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 3.0000 | 3.0000 | 3.0000 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 9 | 9 | 9 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000969 | 0.130606 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 23.16 | 11.65 |

| Model | Parameters | seed 42 (s) | seed 43 (s) | seed 44 (s) | Total epoch time (s) |
|---|---:|---:|---:|---:|---:|
| main-only | 5,704,228 | 3393.8 | 3429.9 | 3446.8 | 10270.5 |
| signal-separate-projection-v1 | 5,786,404 | 3577.8 | 3579.1 | 3582.2 | 10739.1 |

パラメータ数は保存設定とモデル定義からCPU上で再構成して計数（bufferを除外）。時間は学習・検証ログの各エポック所要時間の合計であり、全処理の実時間ではない。

### 考察
Macro F1 0.9057 → 0.9034; angle MAE 13.5340 → 14.0773°; 2–5 m RMSE 0.7453 → 0.7480 m; Green precision 0.9268 → 0.8896, recall 0.7857 → 0.8095; Red→Green 3→4, No-Light→Green 5→9 (total 8→13). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習・評価はexit 0で終了した。

学習・検証のログ時間はmain-onlyの1.05倍、パラメータ差は+82,176。

## English

### Purpose

Measure the effect of sharing one final feature projection between signal and crosswalk tasks.

### Method

Add a signal-only 256-dimensional linear projection after global pooling. Preserve the depth decoder, crosswalk head, losses, and data.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `separate-signal-projection` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/signal_separate_projection_v1/separate-signal-projection/<condition>/`. Each seed runs 100 epochs per condition.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 57/72/73; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.9980 | 14.1850 → 14.2972 | 13.8100 → 12.9367 | 13.5340 → 14.0773 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7347 | 0.7519 → 0.7366 | 0.7471 → 0.7725 | 0.7453 → 0.7480 |
| Macro F1 | 0.9039 → 0.9053 | 0.9025 → 0.9068 | 0.9107 → 0.8982 | 0.9057 → 0.9034 |
| No-Light precision | 0.9833 → 0.9823 | 0.9783 → 0.9823 | 0.9783 → 0.9743 | 0.9800 → 0.9796 |
| No-Light recall | 0.9916 → 0.9905 | 0.9968 → 0.9937 | 0.9968 → 0.9968 | 0.9951 → 0.9937 |
| No-Light f1 | 0.9874 → 0.9864 | 0.9875 → 0.9880 | 0.9875 → 0.9854 | 0.9875 → 0.9866 |
| Green precision | 0.9000 → 0.8333 | 0.9375 → 0.9189 | 0.9429 → 0.9167 | 0.9268 → 0.8896 |
| Green recall | 0.8571 → 0.8333 | 0.7143 → 0.8095 | 0.7857 → 0.7857 | 0.7857 → 0.8095 |
| Green f1 | 0.8780 → 0.8333 | 0.8108 → 0.8608 | 0.8571 → 0.8462 | 0.8487 → 0.8467 |
| Red precision | 0.8800 → 0.9452 | 0.9589 → 0.9067 | 0.9571 → 0.9692 | 0.9320 → 0.9404 |
| Red recall | 0.8148 → 0.8519 | 0.8642 → 0.8395 | 0.8272 → 0.7778 | 0.8354 → 0.8230 |
| Red f1 | 0.8462 → 0.8961 | 0.9091 → 0.8718 | 0.8874 → 0.8630 | 0.8809 → 0.8770 |
| Red → Green | 1 → 2 | 1 → 1 | 1 → 1 | 1.00 → 1.33 |
| No-Light → Green | 3 → 5 | 1 → 2 | 1 → 2 | 1.67 → 3.00 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.0773 | 14.0773 | 14.0842 |
| 2–5 m depth RMSE (m) | 0.7480 | 0.7480 | 0.7479 |
| Macro F1 | 0.9034 | 0.9034 | 0.9056 |
| No-Light precision | 0.9796 | 0.9796 | 0.9796 |
| No-Light recall | 0.9937 | 0.9937 | 0.9937 |
| No-Light f1 | 0.9866 | 0.9866 | 0.9866 |
| Green precision | 0.8896 | 0.8896 | 0.8904 |
| Green recall | 0.8095 | 0.8095 | 0.8175 |
| Green f1 | 0.8467 | 0.8467 | 0.8515 |
| Red precision | 0.9404 | 0.9404 | 0.9445 |
| Red recall | 0.8230 | 0.8230 | 0.8230 |
| Red f1 | 0.8770 | 0.8770 | 0.8788 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 3.0000 | 3.0000 | 3.0000 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 9 | 9 | 9 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000969 | 0.130606 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 23.16 | 11.65 |

| Model | Parameters | seed 42 (s) | seed 43 (s) | seed 44 (s) | Total epoch time (s) |
|---|---:|---:|---:|---:|---:|
| main-only | 5,704,228 | 3393.8 | 3429.9 | 3446.8 | 10270.5 |
| signal-separate-projection-v1 | 5,786,404 | 3577.8 | 3579.1 | 3582.2 | 10739.1 |

Parameter counts are reconstructed from the saved configuration and the branch model constructor on CPU, excluding buffers. Epoch times sum saved training/validation log durations, not complete wall-clock time.

### Discussion
Macro F1 0.9057 → 0.9034; angle MAE 13.5340 → 14.0773°; 2–5 m RMSE 0.7453 → 0.7480 m; Green precision 0.9268 → 0.8896, recall 0.7857 → 0.8095; Red→Green 3→4, No-Light→Green 5→9 (total 8→13). Macro F1 worsened, angle MAE worsened, depth worsened. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: Training and evaluation returned exit 0.

Logged epoch time ratio: 1.05x versus main-only; parameter difference +82,176.

Related work / 関連研究: https://openaccess.thecvf.com/content/CVPR2025/papers/Qin_Towards_Consistent_Multi-Task_Learning_Unlocking_the_Potential_of_Task-Specific_Parameters_CVPR_2025_paper.pdf
