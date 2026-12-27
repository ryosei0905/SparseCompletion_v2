# エンコーダー：EfficientNet-B1・B2 / EfficientNet-B1/B2 comparison

## 日本語

### 目的

B0より大きいエンコーダーで3タスクの精度が改善するか検証する。 対照は補助タスク検証ブランチのmain-only。

### 方法

main-onlyに対してエンコーダーだけをB1またはB2へ変更する。入力256×512、4段深度デコーダー、損失は維持する。 finalのtrain 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32、同じ検証スコアによる重み選定。GT/pseudo × raw/canonicalを選択できる。テストは重み選定に使わない。他の実験用コードは設定上無効。

### 実行

PowerShellでこのブランチの作業フォルダを開く。事前確認: START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw。学習: START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw。複数条件を指定でき、引数なしは全条件を順に実行する。ユーザーが手動で起動する。保存先は .local/encoder_efficientnet_b1_b2_v1/。

### 結果

学習前の構造確認では、モデル全体のパラメータ数はB0 5,704,228、B1 8,209,864（+43.9%）、B2 9,355,434（+64.0%）。

2026-12-27、GT/rawのみでB1・B2ともseed 42/43/44各100エポック（計600）を完了。検証データによる選定エポックはB1 70/69/84、B2 86/73/80。6選定重みのSHA256と各1,074枚の独立テストを確認した。他の3条件は未実施。

| モデル | 角度MAE (°) ↓ | 2–5 m RMSE (m) ↓ | 信号Macro F1 ↑ | Green precision / recall ↑ | Red→Green | No-Light→Green |
|---|---:|---:|---:|---:|---:|---:|
| main-only (B0) | 13.534 | 0.74533 | 0.90568 | 0.92679 / 0.78571 | 3 | 5 |
| B1 | 13.872 | 0.75416 | 0.87472 | 0.85721 / 0.73810 | 3 | 13 |
| B2 | 12.900 | 0.73156 | 0.87927 | 0.83085 / 0.72222 | 5 | 14 |

3 seed平均、誤Green件数は3 seedの予測合計（ユニーク画像数ではない）。B1のmain-only差は角度+0.338°、深度+0.00883 m、F1−0.03096。B2は−0.634°、−0.01378 m、−0.02641。

| TFLite | 角度MAE (°) | 2–5 m RMSE (m) | Macro F1 | サイズ概算 (MB) | 深度許容値超過 |
|---|---:|---:|---:|---:|---:|
| B1 FP32 | 13.87167 | 0.75417 | 0.87472 | 32.83 | 0/3 |
| B1 FP16 | 13.87631 | 0.75424 | 0.87472 | 16.50 | 3/3 |
| B2 FP32 | 12.90035 | 0.73157 | 0.87927 | 37.40 | 0/3 |
| B2 FP16 | 12.89729 | 0.73160 | 0.87927 | 18.79 | 3/3 |

21:16にFP32/FP16計12モデルの全テスト完了、モデルSHA256と評価記録の一致を確認。信号混同行列は全seed・精度でPyTorchと一致。3検証サンプルにおける画像内深度誤差p99の最大値はB1 FP32/FP16で0.001216/0.149577 m、B2で0.000639/0.367923 m。

証拠: 各variantの `.local/encoder_efficientnet_b1_b2_v1/<variant>/gt_raw/{selection_lock.json,test_results.csv,test_summary.json,main_only_comparison.json}`、変換・評価は実行管理側の `.local/controlled_queue_20261227/{exports,evaluation}/encoder-efficientnet-b1-b2-v1/`。

### 考察

B1は3指標とも平均で悪化。B2は角度と近距離深度が2/3 seedで改善したが、信号F1・Green precision/recallは平均で悪化し、誤GreenはB0の8件からB1 16件・B2 19件へ増加した。3タスクを同時に改善する仮説は支持されず、安全性優先の用途ではB0を維持する判断が妥当。FP16は容量を半減するものの全6モデルで深度数値許容値を超えたためFP32を優先する。実機推論速度、実歩行距離、道路横断の安全性は未検証。

## English

### Purpose

Test whether B1 or B2 improves all three tasks over the B0 control. The control is the saved main-only variant in branch 2026-12-01-auxiliary-task-ablation-v1.

### Method

Replace only the encoder with B1 or B2; retain 256x512 input, decoder and losses. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32, and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions can be selected. Test data are excluded from checkpoint selection. Other optional experiment paths are disabled.

### Run

Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw for preflight, or START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions may be specified; no arguments selects all. Training starts manually. Outputs are stored under .local/encoder_efficientnet_b1_b2_v1/.

### Results

Pre-training total parameter counts: B0 5,704,228; B1 8,209,864 (+43.9%); B2 9,355,434 (+64.0%).

On 2026-12-27, GT/raw only: both B1 and B2 completed 100 epochs for each seed 42/43/44 (600 epochs total). Validation-selected epochs: B1 70/69/84; B2 86/73/80. All six selected checkpoint hashes and held-out tests of 1,074 images each were verified. The other three conditions were not run.

| Model | Point angle MAE (°) ↓ | 2–5 m RMSE (m) ↓ | Signal macro F1 ↑ | Green precision / recall ↑ | Red→Green | No-Light→Green |
|---|---:|---:|---:|---:|---:|---:|
| main-only (B0) | 13.534 | 0.74533 | 0.90568 | 0.92679 / 0.78571 | 3 | 5 |
| B1 | 13.872 | 0.75416 | 0.87472 | 0.85721 / 0.73810 | 3 | 13 |
| B2 | 12.900 | 0.73156 | 0.87927 | 0.83085 / 0.72222 | 5 | 14 |

Means over three seeds; false-Green counts are summed predictions, not unique images. B1 minus main-only: +0.338° angle, +0.00883 m depth, −0.03096 F1. B2: −0.634°, −0.01378 m, −0.02641.

| TFLite | Angle MAE (°) | 2–5 m RMSE (m) | Macro F1 | Approx. size (MB) | Depth tolerance exceeded |
|---|---:|---:|---:|---:|---:|
| B1 FP32 | 13.87167 | 0.75417 | 0.87472 | 32.83 | 0/3 |
| B1 FP16 | 13.87631 | 0.75424 | 0.87472 | 16.50 | 3/3 |
| B2 FP32 | 12.90035 | 0.73157 | 0.87927 | 37.40 | 0/3 |
| B2 FP16 | 12.89729 | 0.73160 | 0.87927 | 18.79 | 3/3 |

All 12 TFLite models completed held-out testing at 21:16 JST; binary SHA256 and evaluation identity were verified. Every signal confusion matrix matched PyTorch. Across three conversion-validation samples, maximum per-image depth-error p99 was 0.001216/0.149577 m for B1 FP32/FP16 and 0.000639/0.367923 m for B2.

Evidence: `.local/encoder_efficientnet_b1_b2_v1/<variant>/gt_raw/{selection_lock.json,test_results.csv,test_summary.json,main_only_comparison.json}`; exports/tests under the execution-control checkout `.local/controlled_queue_20261227/{exports,evaluation}/encoder-efficientnet-b1-b2-v1/`.

### Discussion

B1 worsened all three means. B2 improved angle and near-range depth in two of three seeds each, but mean signal F1 and Green precision/recall fell; false-Green predictions increased from 8 (B0) to 16 (B1) and 19 (B2). The hypothesis of joint gains is not supported; retain B0 for safety-prioritized use. FP16 roughly halves file size but all six models exceed the depth numerical tolerance, so prefer FP32. On-device latency, walking-distance accuracy and real crossing safety remain unverified.
