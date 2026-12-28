# ImVisibleによる信号事前学習 / ImVisible signal pretraining

## 日本語

### 目的
外部の目視済み信号画像を事前学習に使い、少数の自前Red/Greenに対する初期表現を改善できるか調べる。 [bbox・高さなしのmain-only基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と同条件で比較する。

### 方法
目視済みImVisibleのtrainのみ（No-Light 1,468・Red 853・Green 1,332枚）でエンコーダーと信号ヘッドを15エポック事前学習する。その重みだけを移し、深度・4点などのヘッドは基準と同じ初期化でfinalの自前画像を100エポック学習する。外部のvalid/test画像は事前学習に使わない。

共通条件はfinalのtrain 3,727枚・valid 528枚・test 1,074枚、EfficientNet-B0、4段深度デコーダー、bbox・高さなし、batch 32、FP32、100エポック、seed 42/43/44。GT/pseudo × raw/canonicalを選択できる。各条件は対応する保存済みmain-onlyと同じ検証基準で重みを選び、同じtestで比較する。testは学習や重み選択に使用しない。

### 実行
このブランチのフォルダでPowerShellから実行する。学習は手動起動。引数なしは4条件すべて、複数条件も指定可能。

```powershell
.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\\START_CONTROLLED_EXPERIMENT.cmd
```

結果は `.local/signal_imvisible_pretraining_v1/` に保存する。test後に角度MAE、2–5 m深度RMSE、信号macro F1、各クラスのprecision/recall/F1、Red→Green・No-Light→Green件数を比較する。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 77/67/73。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.5969 | 14.1850 → 14.1798 | 13.8100 → 13.9107 | 13.5340 → 14.2291 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7531 | 0.7519 → 0.7588 | 0.7471 → 0.7902 | 0.7453 → 0.7674 |
| Macro F1 | 0.9039 → 0.9186 | 0.9025 → 0.9062 | 0.9107 → 0.9046 | 0.9057 → 0.9098 |
| No-Light precision | 0.9833 → 0.9834 | 0.9783 → 0.9763 | 0.9783 → 0.9743 | 0.9800 → 0.9780 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9947 | 0.9968 → 0.9958 | 0.9951 → 0.9947 |
| No-Light f1 | 0.9874 → 0.9885 | 0.9875 → 0.9854 | 0.9875 → 0.9849 | 0.9875 → 0.9863 |
| Green precision | 0.9000 → 0.8974 | 0.9375 → 0.9189 | 0.9429 → 0.9444 | 0.9268 → 0.9203 |
| Green recall | 0.8571 → 0.8333 | 0.7143 → 0.8095 | 0.7857 → 0.8095 | 0.7857 → 0.8175 |
| Green f1 | 0.8780 → 0.8642 | 0.8108 → 0.8608 | 0.8571 → 0.8718 | 0.8487 → 0.8656 |
| Red precision | 0.8800 → 0.9459 | 0.9589 → 0.9559 | 0.9571 → 0.9545 | 0.9320 → 0.9521 |
| Red recall | 0.8148 → 0.8642 | 0.8642 → 0.8025 | 0.8272 → 0.7778 | 0.8354 → 0.8148 |
| Red f1 | 0.8462 → 0.9032 | 0.9091 → 0.8725 | 0.8874 → 0.8571 | 0.8809 → 0.8776 |
| Red → Green | 1 → 2 | 1 → 1 | 1 → 1 | 1.00 → 1.33 |
| No-Light → Green | 3 → 2 | 1 → 2 | 1 → 1 | 1.67 → 1.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.2291 | 14.2291 | 14.2410 |
| 2–5 m depth RMSE (m) | 0.7674 | 0.7674 | 0.7675 |
| Macro F1 | 0.9098 | 0.9098 | 0.9105 |
| No-Light precision | 0.9780 | 0.9780 | 0.9780 |
| No-Light recall | 0.9947 | 0.9947 | 0.9951 |
| No-Light f1 | 0.9863 | 0.9863 | 0.9865 |
| Green precision | 0.9203 | 0.9203 | 0.9203 |
| Green recall | 0.8175 | 0.8175 | 0.8175 |
| Green f1 | 0.8656 | 0.8656 | 0.8656 |
| Red precision | 0.9521 | 0.9521 | 0.9564 |
| Red recall | 0.8148 | 0.8148 | 0.8148 |
| Red f1 | 0.8776 | 0.8776 | 0.8796 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 1.6667 | 1.6667 | 1.6667 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 5 | 5 | 5 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000771 | 0.171348 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

ImVisibleのレビュー済み訓練分割のみ（3,653枚：Red 853、Green 1,332、No-Light 1,468）。各seed15エポック（計45）とソース・重みのSHA256を確認。encoder、キーポイント・物体性にも共有されるhead_feat、light_headを転移し、キーポイント・物体性の出力層は直接事前学習していない。外部の検証・test画像は事前学習・重み選択に用いず、元の訓練分割と検証分割で本学習・重み選択を実施。

### 考察
ImVisibleのレビュー済み訓練分割のみ（3,653枚：Red 853、Green 1,332、No-Light 1,468）。各seed15エポック（計45）とソース・重みのSHA256を確認。encoder、キーポイント・物体性にも共有されるhead_feat、light_headを転移し、キーポイント・物体性の出力層は直接事前学習していない。外部の検証・test画像は事前学習・重み選択に用いず、元の訓練分割と検証分割で本学習・重み選択を実施。

Macro F1 0.9057 → 0.9098; angle MAE 13.5340 → 14.2291°; 2–5 m RMSE 0.7453 → 0.7674 m; Green precision 0.9268 → 0.9203, recall 0.7857 → 0.8175; Red→Green 3→4, No-Light→Green 5→5 (total 8→9). 信号F1は改善、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。 初回TFLite評価は実験名の接頭辞により不要なImVisible外部testを有効化し、対応するPyTorch外部評価CSVがないため集計に失敗。途中の4件の出力は保存し、対象フィルタ修正・別キャッシュで全6モデルを指定の固定testのみ再評価した。外部test結果は学習・重み選択・報告比較に使用していない。

## English

### Purpose
Test whether signal-only pretraining on reviewed external images improves initialization for the limited own Red/Green data. Compare with the saved [bbox/height-free main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Method
Pretrain the encoder and signal head for 15 epochs on the reviewed ImVisible train split only (1,468 No-Light, 853 Red and 1,332 Green). Transfer only those weights, initialize depth and other heads as in the control, then fine-tune all tasks on the same final split for 100 epochs. External validation/test images are excluded.

Common protocol: final train 3,727, validation 528, test 1,074; EfficientNet-B0, four-stage depth decoder, no bbox or height, batch 32, FP32, 100 epochs, seeds 42/43/44. GT/pseudo × raw/canonical conditions are selectable. Checkpoints use the matching main-only validation reference; the fixed test is used only after selection.

### Run
From PowerShell in this branch, run `.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw` for preflight, or omit `--verify` to train. Multiple conditions may follow `--condition`; no arguments run all four. Training starts only when invoked by the user.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 77/67/73; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.5969 | 14.1850 → 14.1798 | 13.8100 → 13.9107 | 13.5340 → 14.2291 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7531 | 0.7519 → 0.7588 | 0.7471 → 0.7902 | 0.7453 → 0.7674 |
| Macro F1 | 0.9039 → 0.9186 | 0.9025 → 0.9062 | 0.9107 → 0.9046 | 0.9057 → 0.9098 |
| No-Light precision | 0.9833 → 0.9834 | 0.9783 → 0.9763 | 0.9783 → 0.9743 | 0.9800 → 0.9780 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9947 | 0.9968 → 0.9958 | 0.9951 → 0.9947 |
| No-Light f1 | 0.9874 → 0.9885 | 0.9875 → 0.9854 | 0.9875 → 0.9849 | 0.9875 → 0.9863 |
| Green precision | 0.9000 → 0.8974 | 0.9375 → 0.9189 | 0.9429 → 0.9444 | 0.9268 → 0.9203 |
| Green recall | 0.8571 → 0.8333 | 0.7143 → 0.8095 | 0.7857 → 0.8095 | 0.7857 → 0.8175 |
| Green f1 | 0.8780 → 0.8642 | 0.8108 → 0.8608 | 0.8571 → 0.8718 | 0.8487 → 0.8656 |
| Red precision | 0.8800 → 0.9459 | 0.9589 → 0.9559 | 0.9571 → 0.9545 | 0.9320 → 0.9521 |
| Red recall | 0.8148 → 0.8642 | 0.8642 → 0.8025 | 0.8272 → 0.7778 | 0.8354 → 0.8148 |
| Red f1 | 0.8462 → 0.9032 | 0.9091 → 0.8725 | 0.8874 → 0.8571 | 0.8809 → 0.8776 |
| Red → Green | 1 → 2 | 1 → 1 | 1 → 1 | 1.00 → 1.33 |
| No-Light → Green | 3 → 2 | 1 → 2 | 1 → 1 | 1.67 → 1.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.2291 | 14.2291 | 14.2410 |
| 2–5 m depth RMSE (m) | 0.7674 | 0.7674 | 0.7675 |
| Macro F1 | 0.9098 | 0.9098 | 0.9105 |
| No-Light precision | 0.9780 | 0.9780 | 0.9780 |
| No-Light recall | 0.9947 | 0.9947 | 0.9951 |
| No-Light f1 | 0.9863 | 0.9863 | 0.9865 |
| Green precision | 0.9203 | 0.9203 | 0.9203 |
| Green recall | 0.8175 | 0.8175 | 0.8175 |
| Green f1 | 0.8656 | 0.8656 | 0.8656 |
| Red precision | 0.9521 | 0.9521 | 0.9564 |
| Red recall | 0.8148 | 0.8148 | 0.8148 |
| Red f1 | 0.8776 | 0.8776 | 0.8796 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 1.6667 | 1.6667 | 1.6667 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 5 | 5 | 5 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000771 | 0.171348 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

ImVisible reviewed training split only (3,653 images: Red 853, Green 1,332, No-Light 1,468); all 15 epochs per seed (45 total), source and checkpoint SHA256 verified. The encoder, shared head_feat projection (also used by the keypoint and objectness heads), and light_head were transferred; their keypoint/objectness output layers were not directly pretrained. No external validation/test images were used for pretraining or weight selection. Final training used the original train split and selection the original validation split.

### Discussion
ImVisible reviewed training split only (3,653 images: Red 853, Green 1,332, No-Light 1,468); all 15 epochs per seed (45 total), source and checkpoint SHA256 verified. The encoder, shared head_feat projection (also used by the keypoint and objectness heads), and light_head were transferred; their keypoint/objectness output layers were not directly pretrained. No external validation/test images were used for pretraining or weight selection. Final training used the original train split and selection the original validation split.

Macro F1 0.9057 → 0.9098; angle MAE 13.5340 → 14.2291°; 2–5 m RMSE 0.7453 → 0.7674 m; Green precision 0.9268 → 0.9203, recall 0.7857 → 0.8175; Red→Green 3→4, No-Light→Green 5→5 (total 8→9). Macro F1 improved, angle MAE worsened, depth worsened. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: No training interruption observed. The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources. The initial TFLite evaluator incorrectly enabled the external ImVisible test by run-name prefix, then failed to aggregate because no paired external PyTorch test CSV existed. The four partial evaluation outputs were preserved; all six exports were reevaluated on the requested final test only with a separate cache and corrected run filter. External test results were not used for training, model selection, or reported comparisons.
