# 信号：中間特徴を使う識別ヘッド / Signal head with intermediate features

## 日本語

### 目的

小さな歩行者信号の情報が最終特徴の全体平均で失われるかを検証する。 対照は補助タスク検証ブランチのmain-only。

### 方法

信号ヘッドだけにエンコーダーの中間段3つの全体平均を連結して入力する。その他のヘッドと損失はmain-onlyと同じ。 finalのtrain 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32、同じ検証スコアによる重み選定。GT/pseudo × raw/canonicalを選択できる。テストは重み選定に使わない。他の実験用コードは設定上無効。

### 実行

PowerShellでこのブランチの作業フォルダを開く。事前確認: START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw。学習: START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw。複数条件を指定でき、引数なしは全条件を順に実行する。ユーザーが手動で起動する。保存先は .local/signal_multiscale_head_v1/。

### 結果

学習前の構造確認: パラメータ数5,704,228→5,825,316（+2.1%）。GT/rawのみseed 42/43/44×100（計300エポック）を2026-12-27 08:04 JSTに完了。選定epoch 72/52/54、選定重みのSHA256確認済み。他3条件は未学習・未評価。固定テスト1,074枚（No-Light 951、Green 42、Red 81）を各seedで評価した。

| Metric / 指標 (3-seed mean) | main-only | PyTorch | FP32 | FP16 |
|---|---:|---:|---:|---:|
| Point-derived angle MAE (°) ↓ | 13.534 | 15.342 | 15.342 | 15.350 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.739783 | 0.739813 | 0.739291 |
| Signal macro F1 ↑ | 0.90568 | 0.91095 | 0.91095 | 0.91164 |
| Green precision ↑ | 0.92679 | 0.95539 | 0.95539 | 0.95539 |
| Green recall ↑ | 0.78571 | 0.77778 | 0.77778 | 0.77778 |
| Red→Green (3-seed sum) ↓ | 3 | 2 | 2 | 2 |
| No-Light→Green (3-seed sum) ↓ | 5 | 3 | 3 | 3 |

| Seed | Selected epoch | Angle MAE (°) | 2–5m RMSE (m) | Signal macro F1 |
|---|---:|---:|---:|---:|
| 42 | 72 | 14.889 | 0.759477 | 0.91769 |
| 43 | 52 | 14.921 | 0.752574 | 0.92115 |
| 44 | 54 | 16.215 | 0.707300 | 0.89401 |

TFLite変換・CPUテストは08:12に全6モデル完了、ファイルSHA256一致。FP32 23,312,560 bytes、FP16 11,724,740 bytes/モデル。3枚の変換時比較の最大画像内深度絶対誤差p99はFP32最大0.000891 m、FP16最大0.131740 m。許容基準超過はFP32 0/3、FP16 3/3。FP32の混同行列はPyTorchと一致。FP16はseed44でNo-Light→Redが1件減少し、その他の混同行列は同じ。実機速度は未測定。

証拠: `gt_raw/selection_lock.json`、`test_results.csv`、`main_only_comparison.json`、キューの `.local/controlled_queue_20261227/exports/signal-multiscale-head-v1/` と `evaluation/signal-multiscale-head-v1/test_comparison.csv`。

### 考察

危険なGreen誤判定は8→5（Red由来3→2、No-Light由来5→3）に減り、Green precisionは改善したが、Green recallは微減。3seedの集計は同一画像を繰り返し評価した予測件数で、固有画像数ではない。信号Macro F1は平均改善（2/3 seed改善）、一方で角度MAEは全seed悪化し、2–5m RMSE改善は1/3 seedのみ。信号改善の候補ではあるが、統合モデルとしては角度精度とのトレードオフが大きい。小信号に限定した効果は対象サイズ別の評価がないため未検証。FP32を数値精度の基準とし、FP16の局所深度誤差に注意。実環境での横断安全性は未検証。

## English

### Purpose

Test whether intermediate encoder features improve recognition of small pedestrian signals. The control is the saved main-only variant in branch 2026-12-01-auxiliary-task-ablation-v1.

### Method

Concatenate global averages of three encoder stages for the signal head; retain other heads and losses. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32, and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions can be selected. Test data are excluded from checkpoint selection. Other optional experiment paths are disabled.

### Run

Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw for preflight, or START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions may be specified; no arguments selects all. Training starts manually. Outputs are stored under .local/signal_multiscale_head_v1/.

### Results

Pre-training structure check: 5,704,228→5,825,316 parameters (+2.1%). Only GT/raw was trained; seeds 42/43/44 ×100 epochs (300 total) finished at 08:04 JST on 2026-12-27. Validation-selected epochs 72/52/54, checkpoint SHA256 verified. The other three conditions were neither trained nor evaluated. Each seed was evaluated on the fixed 1,074 test images (951 No-Light, 42 Green, 81 Red).

| Metric / 指標 (3-seed mean) | main-only | PyTorch | FP32 | FP16 |
|---|---:|---:|---:|---:|
| Point-derived angle MAE (°) ↓ | 13.534 | 15.342 | 15.342 | 15.350 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.739783 | 0.739813 | 0.739291 |
| Signal macro F1 ↑ | 0.90568 | 0.91095 | 0.91095 | 0.91164 |
| Green precision ↑ | 0.92679 | 0.95539 | 0.95539 | 0.95539 |
| Green recall ↑ | 0.78571 | 0.77778 | 0.77778 | 0.77778 |
| Red→Green (3-seed sum) ↓ | 3 | 2 | 2 | 2 |
| No-Light→Green (3-seed sum) ↓ | 5 | 3 | 3 | 3 |

| Seed | Selected epoch | Angle MAE (°) | 2–5m RMSE (m) | Signal macro F1 |
|---|---:|---:|---:|---:|
| 42 | 72 | 14.889 | 0.759477 | 0.91769 |
| 43 | 52 | 14.921 | 0.752574 | 0.92115 |
| 44 | 54 | 16.215 | 0.707300 | 0.89401 |

All six TFLite exports and CPU tests completed at 08:12 JST; hashes verified. Each FP32 file is 23,312,560 bytes; FP16 11,724,740 bytes. Maximum imagewise depth absolute-error p99 across three validation images and all seeds: 0.000891 m FP32, 0.131740 m FP16. Depth-drift criterion exceeded by 0/3 FP32 and 3/3 FP16 pairs. FP32 confusion matrices match PyTorch. FP16 seed 44 had one fewer No-Light→Red error; all other matrix entries were unchanged. Handset latency remains unmeasured.

Evidence: `gt_raw/selection_lock.json`, `test_results.csv`, `main_only_comparison.json`, queue-local `.local/controlled_queue_20261227/exports/signal-multiscale-head-v1/` and `evaluation/signal-multiscale-head-v1/test_comparison.csv`.

### Discussion

Combined false-Green predictions fell from 8 to 5 (Red 3→2, No-Light 5→3), raising Green precision while slightly lowering Green recall. These are repeated seed-frame predictions, not distinct images. Mean signal macro F1 improved (2/3 seeds), but angle MAE worsened in all seeds and only 1/3 improved the 2–5m RMSE. This is a promising signal-specific candidate with an integrated angle trade-off, not a uniform improvement. Small-signal-specific gains were not established because no size-stratified evaluation was performed. Prefer FP32 as the numerical reference; local FP16 depth drift remains. Real-world crossing safety is unverified.
