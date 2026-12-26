# 信号：危険な青判定への損失 / Signal: false-Green penalty

## 日本語

### 目的

[main-only 基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)に対し、赤信号または信号なしを青と判定する誤りを減らせるか検証する。

### 方法

エンコーダー、深度デコーダー、4点ヘッド、信号ヘッド、データ分割、画像サイズ、学習順、重み選定はmain-onlyと同じ。信号の通常の交差エントロピーに、Red・No-Lightの画像で予測Green確率を抑える損失を0.5倍で追加する。クラスごとに平均してから2クラスを平均し、No-Lightの枚数に引きずられないようにする。推論モデルのパラメータ数は変わらない。

共通条件：`final` のtrain 3,727、valid 528、test 1,074枚。100エポック、seed 42/43/44、FP32、batch 32。GT/pseudo × raw/canonicalを選択可能。各条件は対応するmain-onlyの保存済み結果と比較する。テストセットは重み選定に使用しない。

### 実行

PowerShellでこのブランチの作業フォルダに移動してから実行する。`--verify` は入力の照合だけで学習しない。引数なしは4条件すべてを順に実行する。学習は手動で開始する。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\START_CONTROLLED_EXPERIMENT.cmd
```

保存先は `.local/signal_cost_sensitive_v1/`。各条件の `main_only_comparison.json` に対照との差を記録する。

### 結果

GT/rawのみを対象に、seed 42/43/44 ×100エポック（計300）を2026-12-27 04:29 JSTに完了。選定エポックは60/75/80（検証セットで選定、ハッシュ確認済み）。他の3条件は未学習・未評価。テスト1,074枚（No-Light 951、Green 42、Red 81）を各seedで評価した。

| 指標（3 seed平均） | main-only | 提案 PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|---:|
| 4点由来角度MAE (°) ↓ | 13.534 | 14.075 | 14.075 | 14.083 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.720595 | 0.720600 | 0.720566 |
| 信号Macro F1 ↑ | 0.90568 | 0.91358 | 0.91358 | 0.91358 |
| Green precision ↑ | 0.92679 | 0.91266 | 0.91266 | 0.91266 |
| Green recall ↑ | 0.78571 | 0.79365 | 0.79365 | 0.79365 |
| Red→Green（3 seed合計）↓ | 3 | 2 | 2 | 2 |
| No-Light→Green（3 seed合計）↓ | 5 | 8 | 8 | 8 |

| seed | 選定epoch | 角度MAE (°) | 2–5m RMSE (m) | 信号Macro F1 |
|---|---:|---:|---:|---:|
| 42 | 60 | 14.365 | 0.734486 | 0.90445 |
| 43 | 75 | 14.496 | 0.704172 | 0.91151 |
| 44 | 80 | 13.363 | 0.723126 | 0.92476 |

TFLiteは2026-12-27 05:11 JSTに3 seed×2精度の全6モデルをCPUで変換後評価完了。各モデルのSHA256と選定重みの対応を検証した。FP32: 22,826,588 bytes、FP16: 11,480,724 bytes/モデル。3枚の変換時比較における各seedの最大画像内深度絶対誤差p99の最大値はFP32 0.000756 m、FP16 0.160202 m。深度差の許容基準超過はFP32 0/3、FP16 3/3。全テストで両精度の混同行列はPyTorchと一致したが、FP16の局所深度誤差は残る。実機スマートフォンでの推論速度は未評価。

証拠: `gt_raw/selection_lock.json`、`test_results.csv`、`main_only_comparison.json`、キュー保存先 `.local/controlled_queue_20261227/exports/signal-cost-sensitive-v1/` と `evaluation/signal-cost-sensitive-v1/test_comparison.csv`（ローカル保存）。

### 考察

Red→Greenは3→2に減ったが、No-Light→Greenは5→8に増え、危険なGreen誤判定は合計8→10に増えた（同一テスト画像×3 seedの予測数であり、固有画像数ではない）。Macro F1と2–5m RMSEは全seedで改善した一方、平均角度誤差とGreen precisionは悪化した。したがって当初の危険なGreen抑制の目的は達成されず、採用判断は保留する。FP32を数値精度の基準とし、FP16は容量削減と深度差の診断用とする。実際の横断安全性や歩行距離精度はこの評価から保証できない。

## English

### Purpose

Test whether an explicit false-Green penalty reduces Red→Green and No-Light→Green errors against the saved [main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Method

Keep the encoder, depth decoder, four-point head, signal head, split, resolution, schedule, and checkpoint rule unchanged. Add a 0.5-weight penalty on predicted Green probability for Red and No-Light samples, averaging the two classes separately. The inference parameter count is unchanged. The fixed `final` split has 3,727 train, 528 validation and 1,074 test images. Use 100 epochs, seeds 42/43/44, FP32 and batch 32. All four GT/pseudo × raw/canonical conditions are selectable; each is paired with its matching main-only result. The test set is excluded from checkpoint selection.

### Run

Run `START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw` for preflight or `START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw` to train. Multiple conditions may follow `--condition`; no arguments selects all four. Training starts only when the user runs the command. Outputs are stored under `.local/signal_cost_sensitive_v1/`.

### Results

Only GT/raw was trained: seeds 42/43/44 × 100 epochs (300 total), completed at 04:29 JST on 2026-12-27. Validation-selected epochs were 60/75/80; checkpoint hashes matched. The other three conditions were not trained or evaluated. The fixed test contains 1,074 images (951 No-Light, 42 Green, 81 Red) for each seed.

| Metric (3-seed mean) | Main-only | Candidate PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|---:|
| Point-derived angle MAE (°) ↓ | 13.534 | 14.075 | 14.075 | 14.083 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.720595 | 0.720600 | 0.720566 |
| Signal macro F1 ↑ | 0.90568 | 0.91358 | 0.91358 | 0.91358 |
| Green precision ↑ | 0.92679 | 0.91266 | 0.91266 | 0.91266 |
| Green recall ↑ | 0.78571 | 0.79365 | 0.79365 | 0.79365 |
| Red→Green (sum of 3 seeds) ↓ | 3 | 2 | 2 | 2 |
| No-Light→Green (sum of 3 seeds) ↓ | 5 | 8 | 8 | 8 |

| Seed | Selected epoch | Angle MAE (°) | 2–5m RMSE (m) | Signal macro F1 |
|---|---:|---:|---:|---:|
| 42 | 60 | 14.365 | 0.734486 | 0.90445 |
| 43 | 75 | 14.496 | 0.704172 | 0.91151 |
| 44 | 80 | 13.363 | 0.723126 | 0.92476 |

All six TFLite files (three seeds, FP32 and FP16) were exported and evaluated on CPU by 05:11 JST. File hashes and source-checkpoint provenance were verified. Each FP32 file is 22,826,588 bytes; FP16 is 11,480,724 bytes. Maximum per-image depth absolute-error p99 across the three validation inputs and seeds was 0.000756 m (FP32) and 0.160202 m (FP16); 0/3 FP32 and 3/3 FP16 pairs exceeded the reference depth-drift criterion. The full-test confusion matrices match PyTorch for both formats, but localized FP16 depth drift remains. Smartphone latency was not measured.

Evidence: `gt_raw/selection_lock.json`, `test_results.csv`, `main_only_comparison.json`, queue-local `.local/controlled_queue_20261227/exports/signal-cost-sensitive-v1/` and `evaluation/signal-cost-sensitive-v1/test_comparison.csv`.

### Discussion

Red→Green decreased from 3 to 2, but No-Light→Green increased from 5 to 8; combined false-Green predictions rose from 8 to 10. These counts are repeated seed-frame predictions, not distinct images. Macro F1 and 2–5m RMSE improved in every seed, while mean angle MAE and Green precision worsened. The intended false-Green reduction was not achieved overall, so adoption is not recommended on this evidence alone. Prefer FP32 as the numerical reference; FP16 offers size savings but requires depth-drift scrutiny. These offline metrics do not establish real-world crossing safety or walking-distance accuracy.
