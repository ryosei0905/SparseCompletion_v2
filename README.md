# 2026-12-29-signal-exposure-saturation-augmentation-v1

## 日本語

### 目的

日光などで信号機の色が薄く見える条件に対し、学習時の露出・彩度変動の効果を同条件のmain-onlyと比較する。

### 方法

露出と彩度の変化に対する耐性を検証する。補正は学習時のみ適用し、検証・テストは元画像を使用する。 256×512のRGB画像に補正を行う。深度、横断歩道アノテーション、信号ラベルは変更しない。bboxと高さは出力しない。モデル構造、finalの分割、batch 32、FP32、100エポック、seed 42/43/44、検証セットでの重み選定とテスト評価はmain-onlyに揃える。GT/pseudo × raw/canonicalを選べる。設定値は `color_processing.py` に記録する。

### 実行方法

対象ブランチのフォルダで実行する。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定可能。引数なしでは4条件すべてを順番に実行する。結果は `.local/signal_exposure_saturation_augmentation_v1/exposure-saturation/<条件>/` に保存する。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 64/75/55。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 15.2687 | 14.1850 → 14.5154 | 13.8100 → 14.4742 | 13.5340 → 14.7528 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7738 | 0.7519 → 0.7230 | 0.7471 → 0.7276 | 0.7453 → 0.7415 |
| Macro F1 | 0.9039 → 0.9011 | 0.9025 → 0.8876 | 0.9107 → 0.8876 | 0.9057 → 0.8921 |
| No-Light precision | 0.9833 → 0.9772 | 0.9783 → 0.9803 | 0.9783 → 0.9854 | 0.9800 → 0.9810 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9937 | 0.9968 → 0.9905 | 0.9951 → 0.9926 |
| No-Light f1 | 0.9874 → 0.9854 | 0.9875 → 0.9869 | 0.9875 → 0.9879 | 0.9875 → 0.9868 |
| Green precision | 0.9000 → 0.9697 | 0.9375 → 0.8421 | 0.9429 → 0.8919 | 0.9268 → 0.9012 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.7619 | 0.7857 → 0.7857 | 0.7857 → 0.7698 |
| Green f1 | 0.8780 → 0.8533 | 0.8108 → 0.8000 | 0.8571 → 0.8354 | 0.8487 → 0.8296 |
| Red precision | 0.8800 → 0.9054 | 0.9589 → 0.9306 | 0.9571 → 0.8395 | 0.9320 → 0.8918 |
| Red recall | 0.8148 → 0.8272 | 0.8642 → 0.8272 | 0.8272 → 0.8395 | 0.8354 → 0.8313 |
| Red f1 | 0.8462 → 0.8645 | 0.9091 → 0.8758 | 0.8874 → 0.8395 | 0.8809 → 0.8599 |
| Red → Green | 1 → 0 | 1 → 2 | 1 → 1 | 1.00 → 1.00 |
| No-Light → Green | 3 → 1 | 1 → 4 | 1 → 3 | 1.67 → 2.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.7528 | 14.7528 | 14.7801 |
| 2–5 m depth RMSE (m) | 0.7415 | 0.7415 | 0.7415 |
| Macro F1 | 0.8921 | 0.8921 | 0.8921 |
| No-Light precision | 0.9810 | 0.9810 | 0.9810 |
| No-Light recall | 0.9926 | 0.9926 | 0.9926 |
| No-Light f1 | 0.9868 | 0.9868 | 0.9868 |
| Green precision | 0.9012 | 0.9012 | 0.9012 |
| Green recall | 0.7698 | 0.7698 | 0.7698 |
| Green f1 | 0.8296 | 0.8296 | 0.8296 |
| Red precision | 0.8918 | 0.8918 | 0.8918 |
| Red recall | 0.8313 | 0.8313 | 0.8313 |
| Red f1 | 0.8599 | 0.8599 | 0.8599 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 2.6667 | 2.6667 | 2.6667 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 8 | 8 | 8 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000872 | 0.756196 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### 考察
色処理条件：学習時のみガンマ0.8–1.25、彩度0.7–1.3。ランダム補正は学習時のみ適用し、検証・テスト・変換後推論では通常のRGB前処理を使う。Macro F1 0.9057 → 0.8921; angle MAE 13.5340 → 14.7528°; 2–5 m RMSE 0.7453 → 0.7415 m; Green precision 0.9268 → 0.9012, recall 0.7857 → 0.7698; Red→Green 3→3, No-Light→Green 5→8 (total 8→11). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

## English

### Purpose

Compare Training-only exposure and saturation variation with the matching main-only control for signal colors washed out by bright scenes.

### Method

Randomize gamma (0.8 to 1.25) and saturation (0.7 to 1.3) on train images. Apply the variation only in training, leaving validation and test images unchanged. Processing keeps a 256×512 RGB input. Depth and annotation targets remain unchanged. The model omits bbox and height. The final split, batch 32, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test evaluation match main-only. GT/pseudo × raw/canonical are selectable. Exact values are in `color_processing.py`.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions can be specified together. No arguments run all four conditions. Outputs are in `.local/signal_exposure_saturation_augmentation_v1/exposure-saturation/<condition>/`.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 64/75/55; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 15.2687 | 14.1850 → 14.5154 | 13.8100 → 14.4742 | 13.5340 → 14.7528 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7738 | 0.7519 → 0.7230 | 0.7471 → 0.7276 | 0.7453 → 0.7415 |
| Macro F1 | 0.9039 → 0.9011 | 0.9025 → 0.8876 | 0.9107 → 0.8876 | 0.9057 → 0.8921 |
| No-Light precision | 0.9833 → 0.9772 | 0.9783 → 0.9803 | 0.9783 → 0.9854 | 0.9800 → 0.9810 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9937 | 0.9968 → 0.9905 | 0.9951 → 0.9926 |
| No-Light f1 | 0.9874 → 0.9854 | 0.9875 → 0.9869 | 0.9875 → 0.9879 | 0.9875 → 0.9868 |
| Green precision | 0.9000 → 0.9697 | 0.9375 → 0.8421 | 0.9429 → 0.8919 | 0.9268 → 0.9012 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.7619 | 0.7857 → 0.7857 | 0.7857 → 0.7698 |
| Green f1 | 0.8780 → 0.8533 | 0.8108 → 0.8000 | 0.8571 → 0.8354 | 0.8487 → 0.8296 |
| Red precision | 0.8800 → 0.9054 | 0.9589 → 0.9306 | 0.9571 → 0.8395 | 0.9320 → 0.8918 |
| Red recall | 0.8148 → 0.8272 | 0.8642 → 0.8272 | 0.8272 → 0.8395 | 0.8354 → 0.8313 |
| Red f1 | 0.8462 → 0.8645 | 0.9091 → 0.8758 | 0.8874 → 0.8395 | 0.8809 → 0.8599 |
| Red → Green | 1 → 0 | 1 → 2 | 1 → 1 | 1.00 → 1.00 |
| No-Light → Green | 3 → 1 | 1 → 4 | 1 → 3 | 1.67 → 2.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.7528 | 14.7528 | 14.7801 |
| 2–5 m depth RMSE (m) | 0.7415 | 0.7415 | 0.7415 |
| Macro F1 | 0.8921 | 0.8921 | 0.8921 |
| No-Light precision | 0.9810 | 0.9810 | 0.9810 |
| No-Light recall | 0.9926 | 0.9926 | 0.9926 |
| No-Light f1 | 0.9868 | 0.9868 | 0.9868 |
| Green precision | 0.9012 | 0.9012 | 0.9012 |
| Green recall | 0.7698 | 0.7698 | 0.7698 |
| Green f1 | 0.8296 | 0.8296 | 0.8296 |
| Red precision | 0.8918 | 0.8918 | 0.8918 |
| Red recall | 0.8313 | 0.8313 | 0.8313 |
| Red f1 | 0.8599 | 0.8599 | 0.8599 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 2.6667 | 2.6667 | 2.6667 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 8 | 8 | 8 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000872 | 0.756196 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### Discussion
Color profile: training-only gamma 0.8–1.25 and saturation 0.7–1.3. Random augmentation is training-only; validation, test and exported inference use ordinary RGB preprocessing. Macro F1 0.9057 → 0.8921; angle MAE 13.5340 → 14.7528°; 2–5 m RMSE 0.7453 → 0.7415 m; Green precision 0.9268 → 0.9012, recall 0.7857 → 0.7698; Red→Green 3→3, No-Light→Green 5→8 (total 8→11). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.
