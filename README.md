# 危険な誤判定を対象にした難例学習 / Online hard-negative mining

## 日本語

### 目的
Red・No-LightをGreenと誤判定しやすい訓練画像に学習を集中させる。 [bbox・高さなしのmain-only基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と同条件で比較する。

### 方法
通常の3クラス交差エントロピーを保持する。各訓練バッチのRedとNo-Lightを別々にGreen予測確率で順位付けし、各クラス上位25%の交差エントロピーをクラス平均して0.5倍で加える。選別に検証・テスト画像を使わない。

共通条件はfinalのtrain 3,727枚・valid 528枚・test 1,074枚、EfficientNet-B0、4段深度デコーダー、bbox・高さなし、batch 32、FP32、100エポック、seed 42/43/44。GT/pseudo × raw/canonicalを選択できる。各条件は対応する保存済みmain-onlyと同じ検証基準で重みを選び、同じtestで比較する。testは学習や重み選択に使用しない。

### 実行
このブランチのフォルダでPowerShellから実行する。学習は手動起動。引数なしは4条件すべて、複数条件も指定可能。

```powershell
.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\\START_CONTROLLED_EXPERIMENT.cmd
```

結果は `.local/signal_hard_negative_mining_v1/` に保存する。test後に角度MAE、2–5 m深度RMSE、信号macro F1、各クラスのprecision/recall/F1、Red→Green・No-Light→Green件数を比較する。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 82/75/79。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.5491 | 14.1850 → 14.1817 | 13.8100 → 13.9652 | 13.5340 → 13.8987 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7380 | 0.7519 → 0.7268 | 0.7471 → 0.7362 | 0.7453 → 0.7337 |
| Macro F1 | 0.9039 → 0.9200 | 0.9025 → 0.9208 | 0.9107 → 0.9022 | 0.9057 → 0.9143 |
| No-Light precision | 0.9833 → 0.9834 | 0.9783 → 0.9784 | 0.9783 → 0.9813 | 0.9800 → 0.9810 |
| No-Light recall | 0.9916 → 0.9947 | 0.9968 → 0.9979 | 0.9968 → 0.9937 | 0.9951 → 0.9954 |
| No-Light f1 | 0.9874 → 0.9890 | 0.9875 → 0.9880 | 0.9875 → 0.9875 | 0.9875 → 0.9882 |
| Green precision | 0.9000 → 0.9189 | 0.9375 → 0.9697 | 0.9429 → 0.9667 | 0.9268 → 0.9518 |
| Green recall | 0.8571 → 0.8095 | 0.7143 → 0.7619 | 0.7857 → 0.6905 | 0.7857 → 0.7540 |
| Green f1 | 0.8780 → 0.8608 | 0.8108 → 0.8533 | 0.8571 → 0.8056 | 0.8487 → 0.8399 |
| Red precision | 0.8800 → 0.9467 | 0.9589 → 0.9859 | 0.9571 → 0.9136 | 0.9320 → 0.9487 |
| Red recall | 0.8148 → 0.8765 | 0.8642 → 0.8642 | 0.8272 → 0.9136 | 0.8354 → 0.8848 |
| Red f1 | 0.8462 → 0.9103 | 0.9091 → 0.9211 | 0.8874 → 0.9136 | 0.8809 → 0.9150 |
| Red → Green | 1 → 1 | 1 → 0 | 1 → 0 | 1.00 → 0.33 |
| No-Light → Green | 3 → 2 | 1 → 1 | 1 → 1 | 1.67 → 1.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.8987 | 13.8987 | 13.8974 |
| 2–5 m depth RMSE (m) | 0.7337 | 0.7337 | 0.7337 |
| Macro F1 | 0.9143 | 0.9143 | 0.9143 |
| No-Light precision | 0.9810 | 0.9810 | 0.9810 |
| No-Light recall | 0.9954 | 0.9954 | 0.9954 |
| No-Light f1 | 0.9882 | 0.9882 | 0.9882 |
| Green precision | 0.9518 | 0.9518 | 0.9518 |
| Green recall | 0.7540 | 0.7540 | 0.7540 |
| Green f1 | 0.8399 | 0.8399 | 0.8399 |
| Red precision | 0.9487 | 0.9487 | 0.9487 |
| Red recall | 0.8848 | 0.8848 | 0.8848 |
| Red f1 | 0.9150 | 0.9150 | 0.9150 |
| Red → Green | 0.3333 | 0.3333 | 0.3333 |
| No-Light → Green | 1.3333 | 1.3333 | 1.3333 |
| Red → Green (sum) | 1 | 1 | 1 |
| No-Light → Green (sum) | 4 | 4 | 4 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001003 | 0.174049 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### 考察
Macro F1 0.9057 → 0.9143; angle MAE 13.5340 → 13.8987°; 2–5 m RMSE 0.7453 → 0.7337 m; Green precision 0.9268 → 0.9518, recall 0.7857 → 0.7540; Red→Green 3→1, No-Light→Green 5→4 (total 8→5). 信号F1は改善、誤Green総数は減少。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

## English

### Purpose
Focus training on Red and No-Light examples that are currently prone to false Green predictions. Compare with the saved [bbox/height-free main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Method
Keep the ordinary three-class cross-entropy. In each training batch, rank Red and No-Light separately by predicted Green probability, take the top 25% of each class, average their CE losses and add the result at weight 0.5. Validation and test images are never mined.

Common protocol: final train 3,727, validation 528, test 1,074; EfficientNet-B0, four-stage depth decoder, no bbox or height, batch 32, FP32, 100 epochs, seeds 42/43/44. GT/pseudo × raw/canonical conditions are selectable. Checkpoints use the matching main-only validation reference; the fixed test is used only after selection.

### Run
From PowerShell in this branch, run `.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw` for preflight, or omit `--verify` to train. Multiple conditions may follow `--condition`; no arguments run all four. Training starts only when invoked by the user.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 82/75/79; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.5491 | 14.1850 → 14.1817 | 13.8100 → 13.9652 | 13.5340 → 13.8987 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7380 | 0.7519 → 0.7268 | 0.7471 → 0.7362 | 0.7453 → 0.7337 |
| Macro F1 | 0.9039 → 0.9200 | 0.9025 → 0.9208 | 0.9107 → 0.9022 | 0.9057 → 0.9143 |
| No-Light precision | 0.9833 → 0.9834 | 0.9783 → 0.9784 | 0.9783 → 0.9813 | 0.9800 → 0.9810 |
| No-Light recall | 0.9916 → 0.9947 | 0.9968 → 0.9979 | 0.9968 → 0.9937 | 0.9951 → 0.9954 |
| No-Light f1 | 0.9874 → 0.9890 | 0.9875 → 0.9880 | 0.9875 → 0.9875 | 0.9875 → 0.9882 |
| Green precision | 0.9000 → 0.9189 | 0.9375 → 0.9697 | 0.9429 → 0.9667 | 0.9268 → 0.9518 |
| Green recall | 0.8571 → 0.8095 | 0.7143 → 0.7619 | 0.7857 → 0.6905 | 0.7857 → 0.7540 |
| Green f1 | 0.8780 → 0.8608 | 0.8108 → 0.8533 | 0.8571 → 0.8056 | 0.8487 → 0.8399 |
| Red precision | 0.8800 → 0.9467 | 0.9589 → 0.9859 | 0.9571 → 0.9136 | 0.9320 → 0.9487 |
| Red recall | 0.8148 → 0.8765 | 0.8642 → 0.8642 | 0.8272 → 0.9136 | 0.8354 → 0.8848 |
| Red f1 | 0.8462 → 0.9103 | 0.9091 → 0.9211 | 0.8874 → 0.9136 | 0.8809 → 0.9150 |
| Red → Green | 1 → 1 | 1 → 0 | 1 → 0 | 1.00 → 0.33 |
| No-Light → Green | 3 → 2 | 1 → 1 | 1 → 1 | 1.67 → 1.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.8987 | 13.8987 | 13.8974 |
| 2–5 m depth RMSE (m) | 0.7337 | 0.7337 | 0.7337 |
| Macro F1 | 0.9143 | 0.9143 | 0.9143 |
| No-Light precision | 0.9810 | 0.9810 | 0.9810 |
| No-Light recall | 0.9954 | 0.9954 | 0.9954 |
| No-Light f1 | 0.9882 | 0.9882 | 0.9882 |
| Green precision | 0.9518 | 0.9518 | 0.9518 |
| Green recall | 0.7540 | 0.7540 | 0.7540 |
| Green f1 | 0.8399 | 0.8399 | 0.8399 |
| Red precision | 0.9487 | 0.9487 | 0.9487 |
| Red recall | 0.8848 | 0.8848 | 0.8848 |
| Red f1 | 0.9150 | 0.9150 | 0.9150 |
| Red → Green | 0.3333 | 0.3333 | 0.3333 |
| No-Light → Green | 1.3333 | 1.3333 | 1.3333 |
| Red → Green (sum) | 1 | 1 | 1 |
| No-Light → Green (sum) | 4 | 4 | 4 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001003 | 0.174049 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### Discussion
Macro F1 0.9057 → 0.9143; angle MAE 13.5340 → 13.8987°; 2–5 m RMSE 0.7453 → 0.7337 m; Green precision 0.9268 → 0.9518, recall 0.7857 → 0.7540; Red→Green 3→1, No-Light→Green 5→4 (total 8→5). Macro F1 improved, angle MAE worsened, depth improved. False-Green total improved; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: No training interruption observed. The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.
