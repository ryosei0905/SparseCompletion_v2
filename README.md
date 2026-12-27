# 階層型信号分類 / Hierarchical signal classification

## 日本語

### 目的
No-Lightと認識可能なRed/Greenをまず分け、その後RedとGreenを分類する。 [bbox・高さなしのmain-only基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と同条件で比較する。

### 方法
信号ヘッドのみを二段構成に変更する。存在確率と色の条件付き確率から3クラスの確率を計算し、従来と同じ3クラス交差エントロピーで学習する。ここで「存在」は物理的な信号機の有無ではなく認識可能な赤・青の状態を指す。

共通条件はfinalのtrain 3,727枚・valid 528枚・test 1,074枚、EfficientNet-B0、4段深度デコーダー、bbox・高さなし、batch 32、FP32、100エポック、seed 42/43/44。GT/pseudo × raw/canonicalを選択できる。各条件は対応する保存済みmain-onlyと同じ検証基準で重みを選び、同じtestで比較する。testは学習や重み選択に使用しない。

### 実行
このブランチのフォルダでPowerShellから実行する。学習は手動起動。引数なしは4条件すべて、複数条件も指定可能。

```powershell
.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\\START_CONTROLLED_EXPERIMENT.cmd
```

結果は `.local/signal_hierarchical_v1/` に保存する。test後に角度MAE、2–5 m深度RMSE、信号macro F1、各クラスのprecision/recall/F1、Red→Green・No-Light→Green件数を比較する。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 95/71/80。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.7562 | 14.1850 → 14.2937 | 13.8100 → 14.1180 | 13.5340 → 14.0559 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7512 | 0.7519 → 0.7311 | 0.7471 → 0.7087 | 0.7453 → 0.7303 |
| Macro F1 | 0.9039 → 0.8820 | 0.9025 → 0.8907 | 0.9107 → 0.8915 | 0.9057 → 0.8881 |
| No-Light precision | 0.9833 → 0.9802 | 0.9783 → 0.9762 | 0.9783 → 0.9804 | 0.9800 → 0.9789 |
| No-Light recall | 0.9916 → 0.9916 | 0.9968 → 0.9937 | 0.9968 → 0.9968 | 0.9951 → 0.9940 |
| No-Light f1 | 0.9874 → 0.9859 | 0.9875 → 0.9849 | 0.9875 → 0.9885 | 0.9875 → 0.9864 |
| Green precision | 0.9000 → 0.8205 | 0.9375 → 0.8571 | 0.9429 → 0.9118 | 0.9268 → 0.8631 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.7143 | 0.7857 → 0.7381 | 0.7857 → 0.7381 |
| Green f1 | 0.8780 → 0.7901 | 0.8108 → 0.7792 | 0.8571 → 0.8158 | 0.8487 → 0.7950 |
| Red precision | 0.8800 → 0.9178 | 0.9589 → 0.9718 | 0.9571 → 0.9178 | 0.9320 → 0.9358 |
| Red recall | 0.8148 → 0.8272 | 0.8642 → 0.8519 | 0.8272 → 0.8272 | 0.8354 → 0.8354 |
| Red f1 | 0.8462 → 0.8701 | 0.9091 → 0.9079 | 0.8874 → 0.8701 | 0.8809 → 0.8827 |
| Red → Green | 1 → 3 | 1 → 1 | 1 → 1 | 1.00 → 1.67 |
| No-Light → Green | 3 → 4 | 1 → 4 | 1 → 2 | 1.67 → 3.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.0559 | 14.0560 | 14.0453 |
| 2–5 m depth RMSE (m) | 0.7303 | 0.7304 | 0.7303 |
| Macro F1 | 0.8881 | 0.8881 | 0.8872 |
| No-Light precision | 0.9789 | 0.9789 | 0.9786 |
| No-Light recall | 0.9940 | 0.9940 | 0.9940 |
| No-Light f1 | 0.9864 | 0.9864 | 0.9863 |
| Green precision | 0.8631 | 0.8631 | 0.8631 |
| Green recall | 0.7381 | 0.7381 | 0.7381 |
| Green f1 | 0.7950 | 0.7950 | 0.7950 |
| Red precision | 0.9358 | 0.9358 | 0.9354 |
| Red recall | 0.8354 | 0.8354 | 0.8313 |
| Red f1 | 0.8827 | 0.8827 | 0.8803 |
| Red → Green | 1.6667 | 1.6667 | 1.6667 |
| No-Light → Green | 3.3333 | 3.3333 | 3.3333 |
| Red → Green (sum) | 5 | 5 | 5 |
| No-Light → Green (sum) | 10 | 10 | 10 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000622 | 0.123077 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.49 |

### 考察
Macro F1 0.9057 → 0.8881; angle MAE 13.5340 → 14.0559°; 2–5 m RMSE 0.7453 → 0.7303 m; Green precision 0.9268 → 0.8631, recall 0.7857 → 0.7381; Red→Green 3→5, No-Light→Green 5→10 (total 8→15). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。 初回ONNX変換はLog(Sigmoid)の数値飽和で−infが生じ失敗。変換時だけ数学的に等価な安定log-sigmoidに置換し、未変更のPyTorch出力との照合を実施。許容誤差は緩和していない。

## English

### Purpose
Split the decision into No-Light versus recognizable Red/Green, then distinguish Red from Green. Compare with the saved [bbox/height-free main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Method
Replace only the signal head with a two-stage probabilistic head. Compose a three-class distribution from a recognizable-color probability and conditional Red/Green probabilities, then use the same three-class cross-entropy. Presence does not claim physical absence of a signal.

Common protocol: final train 3,727, validation 528, test 1,074; EfficientNet-B0, four-stage depth decoder, no bbox or height, batch 32, FP32, 100 epochs, seeds 42/43/44. GT/pseudo × raw/canonical conditions are selectable. Checkpoints use the matching main-only validation reference; the fixed test is used only after selection.

### Run
From PowerShell in this branch, run `.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw` for preflight, or omit `--verify` to train. Multiple conditions may follow `--condition`; no arguments run all four. Training starts only when invoked by the user.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 95/71/80; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.7562 | 14.1850 → 14.2937 | 13.8100 → 14.1180 | 13.5340 → 14.0559 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7512 | 0.7519 → 0.7311 | 0.7471 → 0.7087 | 0.7453 → 0.7303 |
| Macro F1 | 0.9039 → 0.8820 | 0.9025 → 0.8907 | 0.9107 → 0.8915 | 0.9057 → 0.8881 |
| No-Light precision | 0.9833 → 0.9802 | 0.9783 → 0.9762 | 0.9783 → 0.9804 | 0.9800 → 0.9789 |
| No-Light recall | 0.9916 → 0.9916 | 0.9968 → 0.9937 | 0.9968 → 0.9968 | 0.9951 → 0.9940 |
| No-Light f1 | 0.9874 → 0.9859 | 0.9875 → 0.9849 | 0.9875 → 0.9885 | 0.9875 → 0.9864 |
| Green precision | 0.9000 → 0.8205 | 0.9375 → 0.8571 | 0.9429 → 0.9118 | 0.9268 → 0.8631 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.7143 | 0.7857 → 0.7381 | 0.7857 → 0.7381 |
| Green f1 | 0.8780 → 0.7901 | 0.8108 → 0.7792 | 0.8571 → 0.8158 | 0.8487 → 0.7950 |
| Red precision | 0.8800 → 0.9178 | 0.9589 → 0.9718 | 0.9571 → 0.9178 | 0.9320 → 0.9358 |
| Red recall | 0.8148 → 0.8272 | 0.8642 → 0.8519 | 0.8272 → 0.8272 | 0.8354 → 0.8354 |
| Red f1 | 0.8462 → 0.8701 | 0.9091 → 0.9079 | 0.8874 → 0.8701 | 0.8809 → 0.8827 |
| Red → Green | 1 → 3 | 1 → 1 | 1 → 1 | 1.00 → 1.67 |
| No-Light → Green | 3 → 4 | 1 → 4 | 1 → 2 | 1.67 → 3.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.0559 | 14.0560 | 14.0453 |
| 2–5 m depth RMSE (m) | 0.7303 | 0.7304 | 0.7303 |
| Macro F1 | 0.8881 | 0.8881 | 0.8872 |
| No-Light precision | 0.9789 | 0.9789 | 0.9786 |
| No-Light recall | 0.9940 | 0.9940 | 0.9940 |
| No-Light f1 | 0.9864 | 0.9864 | 0.9863 |
| Green precision | 0.8631 | 0.8631 | 0.8631 |
| Green recall | 0.7381 | 0.7381 | 0.7381 |
| Green f1 | 0.7950 | 0.7950 | 0.7950 |
| Red precision | 0.9358 | 0.9358 | 0.9354 |
| Red recall | 0.8354 | 0.8354 | 0.8313 |
| Red f1 | 0.8827 | 0.8827 | 0.8803 |
| Red → Green | 1.6667 | 1.6667 | 1.6667 |
| No-Light → Green | 3.3333 | 3.3333 | 3.3333 |
| Red → Green (sum) | 5 | 5 | 5 |
| No-Light → Green (sum) | 10 | 10 | 10 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000622 | 0.123077 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.49 |

### Discussion
Macro F1 0.9057 → 0.8881; angle MAE 13.5340 → 14.0559°; 2–5 m RMSE 0.7453 → 0.7303 m; Green precision 0.9268 → 0.8631, recall 0.7857 → 0.7381; Red→Green 3→5, No-Light→Green 5→10 (total 8→15). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: No training interruption observed. The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources. Initial ONNX export failed because Log(Sigmoid) saturated to −inf; export-only stable log-sigmoid rewrite, checked against the unmodified PyTorch reference. No thresholds were relaxed.
