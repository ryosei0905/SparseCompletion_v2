# 深度：5段デコーダー / Five-stage depth decoder

## 日本語

### 目的

最終の双線形拡大に代えて入力解像度で学習する段を追加し、近距離の境界が改善するか検証する。 対照は補助タスク検証ブランチのmain-only。

### 方法

B0、信号・4点ヘッドと損失を維持し、深度デコーダーの最後にRGBを合流させる5段目を追加する。 finalのtrain 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32、同じ検証スコアによる重み選定。GT/pseudo × raw/canonicalを選択できる。テストは重み選定に使わない。他の実験用コードは設定上無効。

### 実行

PowerShellでこのブランチの作業フォルダを開く。事前確認: START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw。学習: START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw。複数条件を指定でき、引数なしは全条件を順に実行する。ユーザーが手動で起動する。保存先は .local/depth_five_stage_decoder_v1/。

### 結果

学習前の構造確認では、モデル全体のパラメータ数は5,704,228 → 5,705,868（+1,640、+0.029%）。

2026-12-28 00:24 JST、GT/rawのみでseed 42/43/44各100エポック（計300）を正常完了。選定エポックは78/56/53。選定重みSHA256と各1,074枚の独立テストを確認。他の3条件は未実施。

| モデル | 角度MAE (°) ↓ | 2–5 m RMSE (m) ↓ | 信号Macro F1 ↑ | Green precision / recall ↑ | Red→Green | No-Light→Green |
|---|---:|---:|---:|---:|---:|---:|
| main-only | 13.534 | 0.74533 | 0.90568 | 0.92679 / 0.78571 | 3 | 5 |
| 5段デコーダー | 13.658 | 0.74166 | 0.91448 | 0.95475 / 0.80159 | 3 | 2 |

3 seed平均、誤Green件数は3 seedの予測合計（ユニーク画像数ではない）。main-onlyとの差は角度+0.124°、深度−0.00367 m、F1+0.00881。

| TFLite | 角度MAE (°) | 2–5 m RMSE (m) | Macro F1 | サイズ (bytes) | 深度許容値超過 |
|---|---:|---:|---:|---:|---:|
| FP32 | 13.65837 | 0.74168 | 0.91448 | 22,839,780 | 0/3 |
| FP16 | 13.66292 | 0.74183 | 0.91448 | 11,491,664 | 3/3 |

00:36に6モデルの全テスト・SHA256照合完了。信号混同行列は全seed・精度でPyTorchと一致。3検証サンプルでの画像内深度誤差p99最大値はFP32 0.001661 m、FP16 0.429850 m。

証拠: `.local/depth_five_stage_decoder_v1/full-resolution-depth/gt_raw/{selection_lock.json,test_results.csv,test_summary.json,main_only_comparison.json}`、変換・評価は実行管理側の `.local/controlled_queue_20261227/{exports,evaluation}/depth-five-stage-decoder-v1/`。

### 考察

近距離RMSEは平均で0.00367 m改善（2/3 seed）、信号F1は2/3 seedで改善、誤Greenは8→5件（Red→Greenは3件のまま）。一方、角度MAEは3 seedとも悪化し、近距離深度の改善幅も小さい。近距離境界そのもの、入口までの歩行距離、端末推論時間は未測定で、実用上の安全性や高速化を結論づけられない。FP16は容量約半分だが全3モデルで深度許容値超過のためFP32を優先する。

## English

### Purpose

Test whether a trainable full-resolution decoder stage improves near-depth boundaries. The control is the saved main-only variant in branch 2026-12-01-auxiliary-task-ablation-v1.

### Method

Add a fifth decoder stage with RGB skip, preserving B0, other heads and losses. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32, and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions can be selected. Test data are excluded from checkpoint selection. Other optional experiment paths are disabled.

### Run

Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw for preflight, or START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions may be specified; no arguments selects all. Training starts manually. Outputs are stored under .local/depth_five_stage_decoder_v1/.

### Results

Pre-training total parameters: 5,704,228 → 5,705,868 (+1,640; +0.029%).

On 2026-12-28 at 00:24 JST, GT/raw only completed 100 epochs per seed 42/43/44 (300 total). Validation-selected epochs: 78/56/53. Verified checkpoint SHA256 and each held-out test of 1,074 images. The other three conditions were not run.

| Model | Point-angle MAE (°) ↓ | 2–5 m RMSE (m) ↓ | Signal macro F1 ↑ | Green precision / recall ↑ | Red→Green | No-Light→Green |
|---|---:|---:|---:|---:|---:|---:|
| main-only | 13.534 | 0.74533 | 0.90568 | 0.92679 / 0.78571 | 3 | 5 |
| Five-stage decoder | 13.658 | 0.74166 | 0.91448 | 0.95475 / 0.80159 | 3 | 2 |

Three-seed means; false-Green counts sum predictions, not unique images. Difference from main-only: +0.124° angle, −0.00367 m depth, +0.00881 F1.

| TFLite | Angle MAE (°) | 2–5 m RMSE (m) | Macro F1 | Size (bytes) | Depth tolerance exceeded |
|---|---:|---:|---:|---:|---:|
| FP32 | 13.65837 | 0.74168 | 0.91448 | 22,839,780 | 0/3 |
| FP16 | 13.66292 | 0.74183 | 0.91448 | 11,491,664 | 3/3 |

All six TFLite models completed held-out tests and SHA256 verification at 00:36 JST. All signal confusion matrices matched PyTorch. Across three conversion-validation samples, maximum per-image depth-error p99 was 0.001661 m for FP32 and 0.429850 m for FP16.

Evidence: `.local/depth_five_stage_decoder_v1/full-resolution-depth/gt_raw/{selection_lock.json,test_results.csv,test_summary.json,main_only_comparison.json}`; exports/tests under the execution-control checkout `.local/controlled_queue_20261227/{exports,evaluation}/depth-five-stage-decoder-v1/`.

### Discussion

Near-depth RMSE improved by 0.00367 m on average (two of three seeds), signal macro F1 improved for two of three seeds, and false-Green predictions decreased from eight to five (Red→Green remained three). Angle MAE worsened in all three seeds, and the depth gain was small. Boundary quality itself, walking distance to the entrance, and device latency were not measured; no claim of real-world safety or speed is warranted. FP16 roughly halves size but all three models exceed the depth tolerance, so prefer FP32.
