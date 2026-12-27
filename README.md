# 深度：予測入口での距離損失 / Depth loss at predicted entrance

## 日本語

### 目的

アプリで生じた入口距離の過大推定を減らせるか検証する。 対照は補助タスク検証ブランチのmain-only。

### 方法

この追加損失では、欠損が0.001 mに丸められた画素を教師から除外する。既存の深度損失やmain-onlyのマスク処理は変更しない。

既存の深度・4点損失を維持し、予測した手前2点の中点で深度をサンプリングする。教師は正解入口付近の有効センサ深度の中央値。Smooth L1損失を0.5倍で加える。 finalのtrain 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32、同じ検証スコアによる重み選定。GT/pseudo × raw/canonicalを選択できる。テストは重み選定に使わない。他の実験用コードは設定上無効。

### 実行

PowerShellでこのブランチの作業フォルダを開く。事前確認: START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw。学習: START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw。複数条件を指定でき、引数なしは全条件を順に実行する。ユーザーが手動で起動する。保存先は .local/depth_predicted_entrance_v1/。

### 結果

GT/rawのみ、seed 42/43/44 ×100（300エポック）を完了。固定テスト1,074枚、検証による選定epoch 88/100/97（main-only 72/69/79）。各100行の学習履歴と選定／評価重みのSHA256一致を確認。他条件は未実施。

| Metric / 指標 (3-seed mean) | main-only | PyTorch | FP32 | FP16 |
|---|---:|---:|---:|---:|
| Point-derived angle MAE (°) ↓ | 13.534 | 23.724 | 23.724 | 23.723 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.753946 | 0.753972 | 0.754108 |
| Signal macro F1 ↑ | 0.90568 | 0.74873 | 0.74873 | 0.74873 |
| Green precision ↑ | 0.92679 | 0.51918 | 0.51918 | 0.51918 |
| Green recall ↑ | 0.78571 | 0.50794 | 0.50794 | 0.50794 |
| Red→Green (3-seed sum) ↓ | 3 | 32 | 32 | 32 |
| No-Light→Green (3-seed sum) ↓ | 5 | 28 | 28 | 28 |

| Seed | Selected epoch | Angle MAE (°), main→candidate | 2–5m RMSE (m), main→candidate | F1, main→candidate |
|---|---:|---:|---:|---:|
| 42 | 88 | 12.607→24.645 | 0.7370→0.7372 | 0.90388→0.69973 |
| 43 | 100 | 14.185→24.008 | 0.7519→0.7515 | 0.90247→0.80547 |
| 44 | 97 | 13.810→22.519 | 0.7471→0.7731 | 0.91069→0.74100 |

FP32/FP16全6モデルを変換・1,074枚で評価し、バイナリと評価記録のSHA256一致を確認。サイズ約22.83/11.48 MB。検証3画像の最大画像別深度p99差はFP32 0.001071m、FP16 0.494925m（基準超過0/3、3/3モデル）。両形式の混同行列はPyTorchと一致。証拠: `.local/depth_predicted_entrance_v1/predicted-entrance-loss/gt_raw/` の selection_lock.json, test_results.csv, main_only_comparison.json。変換・評価: 実験キューの exports/depth-predicted-entrance-v1, evaluation/depth-predicted-entrance-v1。

### 考察

角度MAEと信号macro F1は全seed悪化、2–5m RMSEは平均0.0086m悪化。false-Green合計は8→60（seed別予測の合計、固有画像数ではない）。予測点にも勾配を流す入口深度損失がタスク間の競合を増やした可能性はあるが、原因を検証する勾配実験は未実施。正解入口近傍の有効センサ深度がない場合は追加損失の対象外。この固定テストには独立した入口距離・過大推定の評価がないため、目的の距離改善は未確認。本設定は採用非推奨。FP16の集約指標が近くても深度数値差が大きいためFP32を優先。実機速度未測定。

## English

### Purpose

Test whether supervising depth at the predicted entrance reduces positive app distance errors. The control is the saved main-only variant in branch 2026-12-01-auxiliary-task-ablation-v1.

### Method

Add a 0.5-weight Smooth L1 loss between sampled predicted entrance depth and median valid sensor depth near the annotated entrance. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32, and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions can be selected. Test data are excluded from checkpoint selection. Other optional experiment paths are disabled.

### Run

Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw for preflight, or START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions may be specified; no arguments selects all. Training starts manually. Outputs are stored under .local/depth_predicted_entrance_v1/.

### Results

GT/raw only, all 300 epochs (3 seeds ×100), fixed 1,074-image test; validation-selected epochs 88/100/97 (main-only 72/69/79). Verified 100 history rows per seed and identical selected/evaluation checkpoint SHA256. Other conditions untested.

| Metric / 指標 (3-seed mean) | main-only | PyTorch | FP32 | FP16 |
|---|---:|---:|---:|---:|
| Point-derived angle MAE (°) ↓ | 13.534 | 23.724 | 23.724 | 23.723 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.753946 | 0.753972 | 0.754108 |
| Signal macro F1 ↑ | 0.90568 | 0.74873 | 0.74873 | 0.74873 |
| Green precision ↑ | 0.92679 | 0.51918 | 0.51918 | 0.51918 |
| Green recall ↑ | 0.78571 | 0.50794 | 0.50794 | 0.50794 |
| Red→Green (3-seed sum) ↓ | 3 | 32 | 32 | 32 |
| No-Light→Green (3-seed sum) ↓ | 5 | 28 | 28 | 28 |

| Seed | Selected epoch | Angle MAE (°), main→candidate | 2–5m RMSE (m), main→candidate | F1, main→candidate |
|---|---:|---:|---:|---:|
| 42 | 88 | 12.607→24.645 | 0.7370→0.7372 | 0.90388→0.69973 |
| 43 | 100 | 14.185→24.008 | 0.7519→0.7515 | 0.90247→0.80547 |
| 44 | 97 | 13.810→22.519 | 0.7471→0.7731 | 0.91069→0.74100 |

All six FP32/FP16 TFLite models converted and evaluated on the full 1,074-image test; binary/evaluation SHA256 verified. Size approximately 22.83/11.48 MB. Maximum per-image depth p99 error over three validation inputs: FP32 0.001071m; FP16 0.494925m (criterion exceeded for 0/3 and 3/3 models). Confusion matrices match PyTorch in both formats. Evidence: `.local/depth_predicted_entrance_v1/predicted-entrance-loss/gt_raw/` (selection_lock.json, test_results.csv, main_only_comparison.json); queue exports/depth-predicted-entrance-v1 and evaluation/depth-predicted-entrance-v1.

### Discussion

Angle MAE and signal macro F1 deteriorated in all seeds; mean 2–5m RMSE worsened by 0.0086m. Combined false-Green predictions rose from 8 to 60 (repeated seed-frame predictions, not unique images). Gradients through predicted points may contribute to task interference, but no gradient diagnostic was run. Objects without valid sensor depth near the annotated entrance are excluded from the added loss. This test does not independently evaluate entrance-distance error or overestimation, so the intended benefit is unverified. Do not adopt this setting. Prefer FP32 despite close aggregate FP16 metrics because of local depth drift. Handset latency unmeasured.
