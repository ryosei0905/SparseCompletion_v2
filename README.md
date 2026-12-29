# 2026-12-29-signal-color-difference-v1

## 日本語

### 目的

日光などで信号機の色が薄く見える条件に対し、赤と青緑の色差強調の効果を同条件のmain-onlyと比較する。

### 方法

赤と青緑の差を強調する前処理の効果を検証する。学習・検証・テストで同じ補正を適用する。 256×512のRGB画像に補正を行う。深度、横断歩道アノテーション、信号ラベルは変更しない。bboxと高さは出力しない。モデル構造、finalの分割、batch 32、FP32、100エポック、seed 42/43/44、検証セットでの重み選定とテスト評価はmain-onlyに揃える。GT/pseudo × raw/canonicalを選べる。設定値は `color_processing.py` に記録する。

### 実行方法

対象ブランチのフォルダで実行する。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定可能。引数なしでは4条件すべてを順番に実行する。結果は `.local/signal_color_difference_v1/color-difference/<条件>/` に保存する。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 81/73/70。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.5862 | 14.1850 → 14.4025 | 13.8100 → 14.2110 | 13.5340 → 14.0666 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7294 | 0.7519 → 0.7188 | 0.7471 → 0.7196 | 0.7453 → 0.7226 |
| Macro F1 | 0.9039 → 0.9183 | 0.9025 → 0.8598 | 0.9107 → 0.8863 | 0.9057 → 0.8881 |
| No-Light precision | 0.9833 → 0.9823 | 0.9783 → 0.9742 | 0.9783 → 0.9793 | 0.9800 → 0.9786 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9937 | 0.9968 → 0.9947 | 0.9951 → 0.9940 |
| No-Light f1 | 0.9874 → 0.9880 | 0.9875 → 0.9839 | 0.9875 → 0.9870 | 0.9875 → 0.9863 |
| Green precision | 0.9000 → 0.9000 | 0.9375 → 0.8387 | 0.9429 → 0.9091 | 0.9268 → 0.8826 |
| Green recall | 0.8571 → 0.8571 | 0.7143 → 0.6190 | 0.7857 → 0.7143 | 0.7857 → 0.7302 |
| Green f1 | 0.8780 → 0.8780 | 0.8108 → 0.7123 | 0.8571 → 0.8000 | 0.8487 → 0.7968 |
| Red precision | 0.8800 → 0.9444 | 0.9589 → 0.9315 | 0.9571 → 0.9067 | 0.9320 → 0.9275 |
| Red recall | 0.8148 → 0.8395 | 0.8642 → 0.8395 | 0.8272 → 0.8395 | 0.8354 → 0.8395 |
| Red f1 | 0.8462 → 0.8889 | 0.9091 → 0.8831 | 0.8874 → 0.8718 | 0.8809 → 0.8813 |
| Red → Green | 1 → 1 | 1 → 1 | 1 → 1 | 1.00 → 1.00 |
| No-Light → Green | 3 → 3 | 1 → 4 | 1 → 2 | 1.67 → 3.00 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.0666 | 14.0666 | 14.0592 |
| 2–5 m depth RMSE (m) | 0.7226 | 0.7226 | 0.7226 |
| Macro F1 | 0.8881 | 0.8881 | 0.8893 |
| No-Light precision | 0.9786 | 0.9786 | 0.9786 |
| No-Light recall | 0.9940 | 0.9940 | 0.9944 |
| No-Light f1 | 0.9863 | 0.9863 | 0.9864 |
| Green precision | 0.8826 | 0.8826 | 0.8919 |
| Green recall | 0.7302 | 0.7302 | 0.7302 |
| Green f1 | 0.7968 | 0.7968 | 0.8001 |
| Red precision | 0.9275 | 0.9275 | 0.9275 |
| Red recall | 0.8395 | 0.8395 | 0.8395 |
| Red f1 | 0.8813 | 0.8813 | 0.8813 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 3.0000 | 3.0000 | 2.6667 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 9 | 9 | 8 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001072 | 0.104963 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### 考察
色処理条件：固定赤–シアン差の補正、delta 0.15。TFLiteは同じ固定補正（リサイズ・色変換・1回のみ正規化）を施したRGB float32入力が必要であり、補正処理はモデル内に含まれない。Macro F1 0.9057 → 0.8881; angle MAE 13.5340 → 14.0666°; 2–5 m RMSE 0.7453 → 0.7226 m; Green precision 0.9268 → 0.8826, recall 0.7857 → 0.7302; Red→Green 3→3, No-Light→Green 5→9 (total 8→12). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

## English

### Purpose

Compare Red versus cyan color difference with the matching main-only control for signal colors washed out by bright scenes.

### Method

Boost the signed difference between red and cyan components. Use the same processing in train, validation, and test. Processing keeps a 256×512 RGB input. Depth and annotation targets remain unchanged. The model omits bbox and height. The final split, batch 32, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test evaluation match main-only. GT/pseudo × raw/canonical are selectable. Exact values are in `color_processing.py`.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions can be specified together. No arguments run all four conditions. Outputs are in `.local/signal_color_difference_v1/color-difference/<condition>/`.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 81/73/70; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.5862 | 14.1850 → 14.4025 | 13.8100 → 14.2110 | 13.5340 → 14.0666 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7294 | 0.7519 → 0.7188 | 0.7471 → 0.7196 | 0.7453 → 0.7226 |
| Macro F1 | 0.9039 → 0.9183 | 0.9025 → 0.8598 | 0.9107 → 0.8863 | 0.9057 → 0.8881 |
| No-Light precision | 0.9833 → 0.9823 | 0.9783 → 0.9742 | 0.9783 → 0.9793 | 0.9800 → 0.9786 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9937 | 0.9968 → 0.9947 | 0.9951 → 0.9940 |
| No-Light f1 | 0.9874 → 0.9880 | 0.9875 → 0.9839 | 0.9875 → 0.9870 | 0.9875 → 0.9863 |
| Green precision | 0.9000 → 0.9000 | 0.9375 → 0.8387 | 0.9429 → 0.9091 | 0.9268 → 0.8826 |
| Green recall | 0.8571 → 0.8571 | 0.7143 → 0.6190 | 0.7857 → 0.7143 | 0.7857 → 0.7302 |
| Green f1 | 0.8780 → 0.8780 | 0.8108 → 0.7123 | 0.8571 → 0.8000 | 0.8487 → 0.7968 |
| Red precision | 0.8800 → 0.9444 | 0.9589 → 0.9315 | 0.9571 → 0.9067 | 0.9320 → 0.9275 |
| Red recall | 0.8148 → 0.8395 | 0.8642 → 0.8395 | 0.8272 → 0.8395 | 0.8354 → 0.8395 |
| Red f1 | 0.8462 → 0.8889 | 0.9091 → 0.8831 | 0.8874 → 0.8718 | 0.8809 → 0.8813 |
| Red → Green | 1 → 1 | 1 → 1 | 1 → 1 | 1.00 → 1.00 |
| No-Light → Green | 3 → 3 | 1 → 4 | 1 → 2 | 1.67 → 3.00 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.0666 | 14.0666 | 14.0592 |
| 2–5 m depth RMSE (m) | 0.7226 | 0.7226 | 0.7226 |
| Macro F1 | 0.8881 | 0.8881 | 0.8893 |
| No-Light precision | 0.9786 | 0.9786 | 0.9786 |
| No-Light recall | 0.9940 | 0.9940 | 0.9944 |
| No-Light f1 | 0.9863 | 0.9863 | 0.9864 |
| Green precision | 0.8826 | 0.8826 | 0.8919 |
| Green recall | 0.7302 | 0.7302 | 0.7302 |
| Green f1 | 0.7968 | 0.7968 | 0.8001 |
| Red precision | 0.9275 | 0.9275 | 0.9275 |
| Red recall | 0.8395 | 0.8395 | 0.8395 |
| Red f1 | 0.8813 | 0.8813 | 0.8813 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 3.0000 | 3.0000 | 2.6667 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 9 | 9 | 8 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001072 | 0.104963 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### Discussion
Color profile: fixed red–cyan difference adjustment, delta 0.15. TFLite expects RGB float32 after the same fixed preprocessing (resize, color transform, normalize once); the transform is not embedded in the model. Macro F1 0.9057 → 0.8881; angle MAE 13.5340 → 14.0666°; 2–5 m RMSE 0.7453 → 0.7226 m; Green precision 0.9268 → 0.8826, recall 0.7857 → 0.7302; Red→Green 3→3, No-Light→Green 5→9 (total 8→12). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.
