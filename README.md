# 空間注意による信号分類 / Spatial-attention signal head

## 日本語

### 目的
信号位置の正解座標を増やさずに、画像内の重要な領域へ信号分類を集中させる。 [bbox・高さなしのmain-only基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と同条件で比較する。

### 方法
信号ヘッドのみを変更し、中間特徴の各位置に重みを予測してsoftmaxで正規化し、重み付き和から3クラスを出力する。位置ラベルや追加の教師損失は使用しない。

共通条件はfinalのtrain 3,727枚・valid 528枚・test 1,074枚、EfficientNet-B0、4段深度デコーダー、bbox・高さなし、batch 32、FP32、100エポック、seed 42/43/44。GT/pseudo × raw/canonicalを選択できる。各条件は対応する保存済みmain-onlyと同じ検証基準で重みを選び、同じtestで比較する。testは学習や重み選択に使用しない。

### 実行
このブランチのフォルダでPowerShellから実行する。学習は手動起動。引数なしは4条件すべて、複数条件も指定可能。

```powershell
.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\\START_CONTROLLED_EXPERIMENT.cmd
```

結果は `.local/signal_spatial_attention_v1/` に保存する。test後に角度MAE、2–5 m深度RMSE、信号macro F1、各クラスのprecision/recall/F1、Red→Green・No-Light→Green件数を比較する。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 76/68/57。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.0640 | 14.1850 → 14.7503 | 13.8100 → 15.4475 | 13.5340 → 14.4206 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7302 | 0.7519 → 0.7213 | 0.7471 → 0.7334 | 0.7453 → 0.7283 |
| Macro F1 | 0.9039 → 0.8877 | 0.9025 → 0.7149 | 0.9107 → 0.5607 | 0.9057 → 0.7211 |
| No-Light precision | 0.9833 → 0.9731 | 0.9783 → 0.9543 | 0.9783 → 0.9516 | 0.9800 → 0.9597 |
| No-Light recall | 0.9916 → 0.9905 | 0.9968 → 0.9884 | 0.9968 → 0.9716 | 0.9951 → 0.9835 |
| No-Light f1 | 0.9874 → 0.9818 | 0.9875 → 0.9711 | 0.9875 → 0.9615 | 0.9875 → 0.9714 |
| Green precision | 0.9000 → 0.8889 | 0.9375 → 0.6000 | 0.9429 → 0.2000 | 0.9268 → 0.5630 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.2857 | 0.7857 → 0.0476 | 0.7857 → 0.3651 |
| Green f1 | 0.8780 → 0.8205 | 0.8108 → 0.3871 | 0.8571 → 0.0769 | 0.8487 → 0.4282 |
| Red precision | 0.8800 → 0.9286 | 0.9589 → 0.8551 | 0.9571 → 0.6022 | 0.9320 → 0.7953 |
| Red recall | 0.8148 → 0.8025 | 0.8642 → 0.7284 | 0.8272 → 0.6914 | 0.8354 → 0.7407 |
| Red f1 | 0.8462 → 0.8609 | 0.9091 → 0.7867 | 0.8874 → 0.6437 | 0.8809 → 0.7638 |
| Red → Green | 1 → 0 | 1 → 1 | 1 → 2 | 1.00 → 1.00 |
| No-Light → Green | 3 → 4 | 1 → 7 | 1 → 6 | 1.67 → 5.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.4206 | 14.4206 | 14.4382 |
| 2–5 m depth RMSE (m) | 0.7283 | 0.7283 | 0.7282 |
| Macro F1 | 0.7211 | 0.7211 | 0.7211 |
| No-Light precision | 0.9597 | 0.9597 | 0.9597 |
| No-Light recall | 0.9835 | 0.9835 | 0.9835 |
| No-Light f1 | 0.9714 | 0.9714 | 0.9714 |
| Green precision | 0.5630 | 0.5630 | 0.5630 |
| Green recall | 0.3651 | 0.3651 | 0.3651 |
| Green f1 | 0.4282 | 0.4282 | 0.4282 |
| Red precision | 0.7953 | 0.7953 | 0.7953 |
| Red recall | 0.7407 | 0.7407 | 0.7407 |
| Red f1 | 0.7638 | 0.7638 | 0.7638 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 5.6667 | 5.6667 | 5.6667 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 17 | 17 | 17 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000711 | 0.336482 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.91 | 11.52 |

### 考察
Macro F1 0.9057 → 0.7211; angle MAE 13.5340 → 14.4206°; 2–5 m RMSE 0.7453 → 0.7283 m; Green precision 0.9268 → 0.5630, recall 0.7857 → 0.3651; Red→Green 3→3, No-Light→Green 5→17 (total 8→20). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

## English

### Purpose
Focus signal classification on informative image regions without new location annotations. Compare with the saved [bbox/height-free main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Method
Change only the signal head. Predict normalized spatial weights over an intermediate feature map and classify its weighted feature sum. No location labels or extra supervision are used.

Common protocol: final train 3,727, validation 528, test 1,074; EfficientNet-B0, four-stage depth decoder, no bbox or height, batch 32, FP32, 100 epochs, seeds 42/43/44. GT/pseudo × raw/canonical conditions are selectable. Checkpoints use the matching main-only validation reference; the fixed test is used only after selection.

### Run
From PowerShell in this branch, run `.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw` for preflight, or omit `--verify` to train. Multiple conditions may follow `--condition`; no arguments run all four. Training starts only when invoked by the user.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 76/68/57; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.0640 | 14.1850 → 14.7503 | 13.8100 → 15.4475 | 13.5340 → 14.4206 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7302 | 0.7519 → 0.7213 | 0.7471 → 0.7334 | 0.7453 → 0.7283 |
| Macro F1 | 0.9039 → 0.8877 | 0.9025 → 0.7149 | 0.9107 → 0.5607 | 0.9057 → 0.7211 |
| No-Light precision | 0.9833 → 0.9731 | 0.9783 → 0.9543 | 0.9783 → 0.9516 | 0.9800 → 0.9597 |
| No-Light recall | 0.9916 → 0.9905 | 0.9968 → 0.9884 | 0.9968 → 0.9716 | 0.9951 → 0.9835 |
| No-Light f1 | 0.9874 → 0.9818 | 0.9875 → 0.9711 | 0.9875 → 0.9615 | 0.9875 → 0.9714 |
| Green precision | 0.9000 → 0.8889 | 0.9375 → 0.6000 | 0.9429 → 0.2000 | 0.9268 → 0.5630 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.2857 | 0.7857 → 0.0476 | 0.7857 → 0.3651 |
| Green f1 | 0.8780 → 0.8205 | 0.8108 → 0.3871 | 0.8571 → 0.0769 | 0.8487 → 0.4282 |
| Red precision | 0.8800 → 0.9286 | 0.9589 → 0.8551 | 0.9571 → 0.6022 | 0.9320 → 0.7953 |
| Red recall | 0.8148 → 0.8025 | 0.8642 → 0.7284 | 0.8272 → 0.6914 | 0.8354 → 0.7407 |
| Red f1 | 0.8462 → 0.8609 | 0.9091 → 0.7867 | 0.8874 → 0.6437 | 0.8809 → 0.7638 |
| Red → Green | 1 → 0 | 1 → 1 | 1 → 2 | 1.00 → 1.00 |
| No-Light → Green | 3 → 4 | 1 → 7 | 1 → 6 | 1.67 → 5.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.4206 | 14.4206 | 14.4382 |
| 2–5 m depth RMSE (m) | 0.7283 | 0.7283 | 0.7282 |
| Macro F1 | 0.7211 | 0.7211 | 0.7211 |
| No-Light precision | 0.9597 | 0.9597 | 0.9597 |
| No-Light recall | 0.9835 | 0.9835 | 0.9835 |
| No-Light f1 | 0.9714 | 0.9714 | 0.9714 |
| Green precision | 0.5630 | 0.5630 | 0.5630 |
| Green recall | 0.3651 | 0.3651 | 0.3651 |
| Green f1 | 0.4282 | 0.4282 | 0.4282 |
| Red precision | 0.7953 | 0.7953 | 0.7953 |
| Red recall | 0.7407 | 0.7407 | 0.7407 |
| Red f1 | 0.7638 | 0.7638 | 0.7638 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 5.6667 | 5.6667 | 5.6667 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 17 | 17 | 17 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000711 | 0.336482 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.91 | 11.52 |

### Discussion
Macro F1 0.9057 → 0.7211; angle MAE 13.5340 → 14.4206°; 2–5 m RMSE 0.7453 → 0.7283 m; Green precision 0.9268 → 0.5630, recall 0.7857 → 0.3651; Red→Green 3→3, No-Light→Green 5→17 (total 8→20). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: No training interruption observed. The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.
