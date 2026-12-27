# 多尺度特徴融合による信号分類 / FPN signal head

## 日本語

### 目的
小さく写る歩行者用信号の情報を高解像度の特徴から回収する。 [bbox・高さなしのmain-only基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と同条件で比較する。

### 方法
信号ヘッドのみを変更し、エンコーダーの3段階の特徴を1×1畳み込みで64チャネルに変換して上位から下位へ加算する。融合後の特徴を4×2に集約して3クラスを出力する。深度・4点・物体有無の出力と損失は維持する。

共通条件はfinalのtrain 3,727枚・valid 528枚・test 1,074枚、EfficientNet-B0、4段深度デコーダー、bbox・高さなし、batch 32、FP32、100エポック、seed 42/43/44。GT/pseudo × raw/canonicalを選択できる。各条件は対応する保存済みmain-onlyと同じ検証基準で重みを選び、同じtestで比較する。testは学習や重み選択に使用しない。

### 実行
このブランチのフォルダでPowerShellから実行する。学習は手動起動。引数なしは4条件すべて、複数条件も指定可能。

```powershell
.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\\START_CONTROLLED_EXPERIMENT.cmd
```

結果は `.local/signal_fpn_v1/` に保存する。test後に角度MAE、2–5 m深度RMSE、信号macro F1、各クラスのprecision/recall/F1、Red→Green・No-Light→Green件数を比較する。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 54/48/76。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.5757 | 14.1850 → 14.9766 | 13.8100 → 13.6142 | 13.5340 → 14.3888 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7320 | 0.7519 → 0.6873 | 0.7471 → 0.7447 | 0.7453 → 0.7213 |
| Macro F1 | 0.9039 → 0.8899 | 0.9025 → 0.8869 | 0.9107 → 0.9078 | 0.9057 → 0.8949 |
| No-Light precision | 0.9833 → 0.9783 | 0.9783 → 0.9813 | 0.9783 → 0.9803 | 0.9800 → 0.9799 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9926 | 0.9968 → 0.9937 | 0.9951 → 0.9933 |
| No-Light f1 | 0.9874 → 0.9859 | 0.9875 → 0.9869 | 0.9875 → 0.9869 | 0.9875 → 0.9866 |
| Green precision | 0.9000 → 0.8611 | 0.9375 → 0.8333 | 0.9429 → 0.9167 | 0.9268 → 0.8704 |
| Green recall | 0.8571 → 0.7381 | 0.7143 → 0.7143 | 0.7857 → 0.7857 | 0.7857 → 0.7460 |
| Green f1 | 0.8780 → 0.7949 | 0.8108 → 0.7692 | 0.8571 → 0.8462 | 0.8487 → 0.8034 |
| Red precision | 0.8800 → 0.9444 | 0.9589 → 0.9342 | 0.9571 → 0.9324 | 0.9320 → 0.9370 |
| Red recall | 0.8148 → 0.8395 | 0.8642 → 0.8765 | 0.8272 → 0.8519 | 0.8354 → 0.8560 |
| Red f1 | 0.8462 → 0.8889 | 0.9091 → 0.9045 | 0.8874 → 0.8903 | 0.8809 → 0.8946 |
| Red → Green | 1 → 2 | 1 → 1 | 1 → 1 | 1.00 → 1.33 |
| No-Light → Green | 3 → 3 | 1 → 5 | 1 → 2 | 1.67 → 3.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.3888 | 14.3888 | 14.3995 |
| 2–5 m depth RMSE (m) | 0.7213 | 0.7213 | 0.7216 |
| Macro F1 | 0.8949 | 0.8949 | 0.8949 |
| No-Light precision | 0.9799 | 0.9799 | 0.9799 |
| No-Light recall | 0.9933 | 0.9933 | 0.9933 |
| No-Light f1 | 0.9866 | 0.9866 | 0.9866 |
| Green precision | 0.8704 | 0.8704 | 0.8704 |
| Green recall | 0.7460 | 0.7460 | 0.7460 |
| Green f1 | 0.8034 | 0.8034 | 0.8034 |
| Red precision | 0.9370 | 0.9370 | 0.9370 |
| Red recall | 0.8560 | 0.8560 | 0.8560 |
| Red f1 | 0.8946 | 0.8946 | 0.8946 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 3.3333 | 3.3333 | 3.3333 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 10 | 10 | 10 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001190 | 0.333923 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 23.62 | 11.88 |

### 考察
Macro F1 0.9057 → 0.8949; angle MAE 13.5340 → 14.3888°; 2–5 m RMSE 0.7453 → 0.7213 m; Green precision 0.9268 → 0.8704, recall 0.7857 → 0.7460; Red→Green 3→4, No-Light→Green 5→10 (total 8→14). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。 初回ONNX変換はadaptive average poolingの入力形状が推論できず失敗。変換時のみ64×32の特徴量を確認し、16×16・stride 16の等価な平均poolで4×2を生成。未変更PyTorchとの許容誤差は維持。

## English

### Purpose
Recover evidence for small pedestrian lights from higher-resolution encoder features. Compare with the saved [bbox/height-free main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Method
Change only the signal head. Convert three encoder stages to 64 channels with 1×1 convolutions, fuse top-down, pool to a 4×2 grid and predict the same three classes. Depth, four-point and objectness outputs and losses remain unchanged.

Common protocol: final train 3,727, validation 528, test 1,074; EfficientNet-B0, four-stage depth decoder, no bbox or height, batch 32, FP32, 100 epochs, seeds 42/43/44. GT/pseudo × raw/canonical conditions are selectable. Checkpoints use the matching main-only validation reference; the fixed test is used only after selection.

### Run
From PowerShell in this branch, run `.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw` for preflight, or omit `--verify` to train. Multiple conditions may follow `--condition`; no arguments run all four. Training starts only when invoked by the user.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 54/48/76; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.5757 | 14.1850 → 14.9766 | 13.8100 → 13.6142 | 13.5340 → 14.3888 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7320 | 0.7519 → 0.6873 | 0.7471 → 0.7447 | 0.7453 → 0.7213 |
| Macro F1 | 0.9039 → 0.8899 | 0.9025 → 0.8869 | 0.9107 → 0.9078 | 0.9057 → 0.8949 |
| No-Light precision | 0.9833 → 0.9783 | 0.9783 → 0.9813 | 0.9783 → 0.9803 | 0.9800 → 0.9799 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9926 | 0.9968 → 0.9937 | 0.9951 → 0.9933 |
| No-Light f1 | 0.9874 → 0.9859 | 0.9875 → 0.9869 | 0.9875 → 0.9869 | 0.9875 → 0.9866 |
| Green precision | 0.9000 → 0.8611 | 0.9375 → 0.8333 | 0.9429 → 0.9167 | 0.9268 → 0.8704 |
| Green recall | 0.8571 → 0.7381 | 0.7143 → 0.7143 | 0.7857 → 0.7857 | 0.7857 → 0.7460 |
| Green f1 | 0.8780 → 0.7949 | 0.8108 → 0.7692 | 0.8571 → 0.8462 | 0.8487 → 0.8034 |
| Red precision | 0.8800 → 0.9444 | 0.9589 → 0.9342 | 0.9571 → 0.9324 | 0.9320 → 0.9370 |
| Red recall | 0.8148 → 0.8395 | 0.8642 → 0.8765 | 0.8272 → 0.8519 | 0.8354 → 0.8560 |
| Red f1 | 0.8462 → 0.8889 | 0.9091 → 0.9045 | 0.8874 → 0.8903 | 0.8809 → 0.8946 |
| Red → Green | 1 → 2 | 1 → 1 | 1 → 1 | 1.00 → 1.33 |
| No-Light → Green | 3 → 3 | 1 → 5 | 1 → 2 | 1.67 → 3.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.3888 | 14.3888 | 14.3995 |
| 2–5 m depth RMSE (m) | 0.7213 | 0.7213 | 0.7216 |
| Macro F1 | 0.8949 | 0.8949 | 0.8949 |
| No-Light precision | 0.9799 | 0.9799 | 0.9799 |
| No-Light recall | 0.9933 | 0.9933 | 0.9933 |
| No-Light f1 | 0.9866 | 0.9866 | 0.9866 |
| Green precision | 0.8704 | 0.8704 | 0.8704 |
| Green recall | 0.7460 | 0.7460 | 0.7460 |
| Green f1 | 0.8034 | 0.8034 | 0.8034 |
| Red precision | 0.9370 | 0.9370 | 0.9370 |
| Red recall | 0.8560 | 0.8560 | 0.8560 |
| Red f1 | 0.8946 | 0.8946 | 0.8946 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 3.3333 | 3.3333 | 3.3333 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 10 | 10 | 10 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001190 | 0.333923 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 23.62 | 11.88 |

### Discussion
Macro F1 0.9057 → 0.8949; angle MAE 13.5340 → 14.3888°; 2–5 m RMSE 0.7453 → 0.7213 m; Green precision 0.9268 → 0.8704, recall 0.7857 → 0.7460; Red→Green 3→4, No-Light→Green 5→10 (total 8→14). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: No training interruption observed. The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources. Initial ONNX export failed because the adaptive average pool input shape was not statically inferred. Export-only fixed 16×16 average pooling (stride 16) at verified 64×32 feature size produces the identical 4×2 pooling; original PyTorch parity thresholds unchanged.
