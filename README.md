# 角度：手前2点の座標損失を重視 / Angle: emphasize near-side points

## 日本語

### 目的

手前側の点2・3の精度を上げると、2中点角度と入口位置が改善するか検証する。 対照は補助タスク検証ブランチのmain-only。

### 方法

4点のL1座標損失で点2・3の重みを2倍にし、平均重みで正規化する。予測ヘッドはmain-onlyと同じ。 finalのtrain 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32、同じ検証スコアによる重み選定。GT/pseudo × raw/canonicalを選択できる。テストは重み選定に使わない。他の実験用コードは設定上無効。

### 実行

PowerShellでこのブランチの作業フォルダを開く。事前確認: START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw。学習: START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw。複数条件を指定でき、引数なしは全条件を順に実行する。ユーザーが手動で起動する。保存先は .local/angle_near_point_weight_v1/。

### 結果

GT/rawのみ、seed 42/43/44 ×100（300エポック）を完了。固定テスト1,074枚、選定epoch 64/82/79（main-only 72/69/79）。各100行の学習履歴と選定重みのSHA256一致を確認。他条件は未実施。テスト結果（3 seed平均）：

| 指標 | main-only | PyTorch | TFLite FP32 | TFLite FP16 |
|---|---:|---:|---:|---:|
| 2中点由来角度MAE (°) ↓ | 13.534 | 14.195 | 14.195 | 14.197 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.774715 | 0.774745 | 0.774703 |
| 信号macro F1 ↑ | 0.90568 | 0.89643 | 0.89643 | 0.89643 |
| Green precision ↑ | 0.92679 | 0.89188 | 0.89188 | 0.89188 |
| Green recall ↑ | 0.78571 | 0.77778 | 0.77778 | 0.77778 |
| Red→Green (3 seed合計) ↓ | 3 | 5 | 5 | 5 |
| No-Light→Green (3 seed合計) ↓ | 5 | 7 | 7 | 7 |

| seed | 選定epoch | 角度MAE (°) main→候補 | 2–5m RMSE main→候補 | F1 main→候補 |
|---|---:|---:|---:|---:|
| 42 | 64 | 12.607→14.734 | 0.7370→0.7889 | 0.90388→0.90606 |
| 43 | 82 | 14.185→13.775 | 0.7519→0.7782 | 0.90247→0.89066 |
| 44 | 79 | 13.810→14.077 | 0.7471→0.7571 | 0.91069→0.89257 |

FP32/FP16全6モデルを変換し、全1,074枚でテスト、バイナリと評価記録のSHA256一致を確認。サイズ22,826,588 / 11,480,724 bytes。3枚の検証入力の深度p99差の基準超過はFP32 0/3モデル、FP16 3/3モデル。混同行列は両形式ともPyTorchと一致。学習証拠は `.local/angle_near_point_weight_v1/near-points-x2/gt_raw/` の selection_lock.json, test_results.csv, main_only_comparison.json。変換・テスト証拠は実験キューの exports/angle-near-point-weight-v1, evaluation/angle-near-point-weight-v1。

### 考察

重み付けは角度MAEを平均0.662°悪化させ、改善は1/3 seed。2–5m RMSEは全seed悪化、false-Greenも8→12（同一画像のseed別予測を含む合計）であり、採用は推奨しない。入口までの実歩行距離は未評価で、深度RMSEはその代替としない。FP16は集約指標が近くても深度の数値差が基準を超えるため、FP32を優先する。端末速度未測定。

## English

### Purpose

Test whether emphasizing near-side points 2 and 3 improves midpoint angle and entrance position. The control is the saved main-only variant in branch 2026-12-01-auxiliary-task-ablation-v1.

### Method

Double the L1 weights for points 2 and 3, normalized by mean point weight. Retain the prediction head. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32, and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions can be selected. Test data are excluded from checkpoint selection. Other optional experiment paths are disabled.

### Run

Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw for preflight, or START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions may be specified; no arguments selects all. Training starts manually. Outputs are stored under .local/angle_near_point_weight_v1/.

### Results

GT/raw only: all 300 epochs (seeds 42/43/44 ×100) completed on the fixed split with 1,074 test images. Validation-selected epochs 64/82/79 (main-only 72/69/79); verified 100 history rows and selected/evaluation weight SHA256 for each seed. Other conditions untested.

| Metric (3-seed mean) | main-only | PyTorch | TFLite FP32 | TFLite FP16 |
|---|---:|---:|---:|---:|
| Point-derived angle MAE (°) ↓ | 13.534 | 14.195 | 14.195 | 14.197 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.774715 | 0.774745 | 0.774703 |
| Signal macro F1 ↑ | 0.90568 | 0.89643 | 0.89643 | 0.89643 |
| Green precision ↑ | 0.92679 | 0.89188 | 0.89188 | 0.89188 |
| Green recall ↑ | 0.78571 | 0.77778 | 0.77778 | 0.77778 |
| Red→Green (3-seed sum) ↓ | 3 | 5 | 5 | 5 |
| No-Light→Green (3-seed sum) ↓ | 5 | 7 | 7 | 7 |

| Seed | Selected epoch | Angle MAE (°), main→candidate | 2–5m RMSE, main→candidate | F1, main→candidate |
|---|---:|---:|---:|---:|
| 42 | 64 | 12.607→14.734 | 0.7370→0.7889 | 0.90388→0.90606 |
| 43 | 82 | 14.185→13.775 | 0.7519→0.7782 | 0.90247→0.89066 |
| 44 | 79 | 13.810→14.077 | 0.7471→0.7571 | 0.91069→0.89257 |

All six TFLite models exported and evaluated on 1,074 test images, binary/evaluation-record SHA256 verified; sizes 22,826,588 / 11,480,724 bytes. Depth drift on three validation inputs exceeds the reference criterion in 0/3 FP32 and 3/3 FP16 models. Confusion matrices agree with PyTorch in both formats. Evidence: `.local/angle_near_point_weight_v1/near-points-x2/gt_raw/` (selection_lock.json, test_results.csv, main_only_comparison.json); queue exports/angle-near-point-weight-v1 and evaluation/angle-near-point-weight-v1.

### Discussion

Angle MAE worsened by 0.662° on average (improved in 1/3 seeds); near-depth RMSE worsened in all seeds, and combined false-Green predictions rose from 8 to 12 (repeated seed-frame predictions, not unique images). Do not adopt this weighting on these results. Walking distance to the entrance was not evaluated; near-depth RMSE is not a substitute. FP16 aggregate metrics are close, yet depth drift exceeds the reference criterion; prefer FP32. Handset latency unmeasured.
