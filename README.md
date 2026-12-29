# 2026-12-29-signal-saturation-v1

## 日本語

### 目的

日光などで信号機の色が薄く見える条件に対し、彩度を1.25倍の効果を同条件のmain-onlyと比較する。

### 方法

明るい場所で薄く見える信号色を強調する効果を検証する。学習・検証・テストで同じ補正を適用する。 256×512のRGB画像に補正を行う。深度、横断歩道アノテーション、信号ラベルは変更しない。bboxと高さは出力しない。モデル構造、finalの分割、batch 32、FP32、100エポック、seed 42/43/44、検証セットでの重み選定とテスト評価はmain-onlyに揃える。GT/pseudo × raw/canonicalを選べる。設定値は `color_processing.py` に記録する。

### 実行方法

対象ブランチのフォルダで実行する。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定可能。引数なしでは4条件すべてを順番に実行する。結果は `.local/signal_saturation_v1/saturation/<条件>/` に保存する。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 65/87/79。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.8541 | 14.1850 → 12.8154 | 13.8100 → 14.2680 | 13.5340 → 13.6458 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7451 | 0.7519 → 0.7373 | 0.7471 → 0.7371 | 0.7453 → 0.7398 |
| Macro F1 | 0.9039 → 0.8865 | 0.9025 → 0.8874 | 0.9107 → 0.9033 | 0.9057 → 0.8924 |
| No-Light precision | 0.9833 → 0.9753 | 0.9783 → 0.9772 | 0.9783 → 0.9803 | 0.9800 → 0.9776 |
| No-Light recall | 0.9916 → 0.9958 | 0.9968 → 0.9916 | 0.9968 → 0.9958 | 0.9951 → 0.9944 |
| No-Light f1 | 0.9874 → 0.9854 | 0.9875 → 0.9843 | 0.9875 → 0.9880 | 0.9875 → 0.9859 |
| Green precision | 0.9000 → 0.9091 | 0.9375 → 0.8611 | 0.9429 → 0.9167 | 0.9268 → 0.8956 |
| Green recall | 0.8571 → 0.7143 | 0.7143 → 0.7381 | 0.7857 → 0.7857 | 0.7857 → 0.7460 |
| Green f1 | 0.8780 → 0.8000 | 0.8108 → 0.7949 | 0.8571 → 0.8462 | 0.8487 → 0.8137 |
| Red precision | 0.8800 → 0.9429 | 0.9589 → 0.9315 | 0.9571 → 0.9306 | 0.9320 → 0.9350 |
| Red recall | 0.8148 → 0.8148 | 0.8642 → 0.8395 | 0.8272 → 0.8272 | 0.8354 → 0.8272 |
| Red f1 | 0.8462 → 0.8742 | 0.9091 → 0.8831 | 0.8874 → 0.8758 | 0.8809 → 0.8777 |
| Red → Green | 1 → 1 | 1 → 1 | 1 → 2 | 1.00 → 1.33 |
| No-Light → Green | 3 → 2 | 1 → 4 | 1 → 1 | 1.67 → 2.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.6458 | 13.6458 | 13.6379 |
| 2–5 m depth RMSE (m) | 0.7398 | 0.7399 | 0.7399 |
| Macro F1 | 0.8924 | 0.8924 | 0.8924 |
| No-Light precision | 0.9776 | 0.9776 | 0.9776 |
| No-Light recall | 0.9944 | 0.9944 | 0.9944 |
| No-Light f1 | 0.9859 | 0.9859 | 0.9859 |
| Green precision | 0.8956 | 0.8956 | 0.8956 |
| Green recall | 0.7460 | 0.7460 | 0.7460 |
| Green f1 | 0.8137 | 0.8137 | 0.8137 |
| Red precision | 0.9350 | 0.9350 | 0.9350 |
| Red recall | 0.8272 | 0.8272 | 0.8272 |
| Red f1 | 0.8777 | 0.8777 | 0.8777 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 2.3333 | 2.3333 | 2.3333 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 7 | 7 | 7 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000683 | 0.138413 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### 考察
色処理条件：固定彩度1.25倍。TFLiteは同じ固定補正（リサイズ・色変換・1回のみ正規化）を施したRGB float32入力が必要であり、補正処理はモデル内に含まれない。Macro F1 0.9057 → 0.8924; angle MAE 13.5340 → 13.6458°; 2–5 m RMSE 0.7453 → 0.7398 m; Green precision 0.9268 → 0.8956, recall 0.7857 → 0.7460; Red→Green 3→4, No-Light→Green 5→7 (total 8→11). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

## English

### Purpose

Compare Saturation x1.25 with the matching main-only control for signal colors washed out by bright scenes.

### Method

Use a fixed 1.25 saturation factor to test washed-out signal colors. Use the same processing in train, validation, and test. Processing keeps a 256×512 RGB input. Depth and annotation targets remain unchanged. The model omits bbox and height. The final split, batch 32, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test evaluation match main-only. GT/pseudo × raw/canonical are selectable. Exact values are in `color_processing.py`.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions can be specified together. No arguments run all four conditions. Outputs are in `.local/signal_saturation_v1/saturation/<condition>/`.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 65/87/79; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.8541 | 14.1850 → 12.8154 | 13.8100 → 14.2680 | 13.5340 → 13.6458 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7451 | 0.7519 → 0.7373 | 0.7471 → 0.7371 | 0.7453 → 0.7398 |
| Macro F1 | 0.9039 → 0.8865 | 0.9025 → 0.8874 | 0.9107 → 0.9033 | 0.9057 → 0.8924 |
| No-Light precision | 0.9833 → 0.9753 | 0.9783 → 0.9772 | 0.9783 → 0.9803 | 0.9800 → 0.9776 |
| No-Light recall | 0.9916 → 0.9958 | 0.9968 → 0.9916 | 0.9968 → 0.9958 | 0.9951 → 0.9944 |
| No-Light f1 | 0.9874 → 0.9854 | 0.9875 → 0.9843 | 0.9875 → 0.9880 | 0.9875 → 0.9859 |
| Green precision | 0.9000 → 0.9091 | 0.9375 → 0.8611 | 0.9429 → 0.9167 | 0.9268 → 0.8956 |
| Green recall | 0.8571 → 0.7143 | 0.7143 → 0.7381 | 0.7857 → 0.7857 | 0.7857 → 0.7460 |
| Green f1 | 0.8780 → 0.8000 | 0.8108 → 0.7949 | 0.8571 → 0.8462 | 0.8487 → 0.8137 |
| Red precision | 0.8800 → 0.9429 | 0.9589 → 0.9315 | 0.9571 → 0.9306 | 0.9320 → 0.9350 |
| Red recall | 0.8148 → 0.8148 | 0.8642 → 0.8395 | 0.8272 → 0.8272 | 0.8354 → 0.8272 |
| Red f1 | 0.8462 → 0.8742 | 0.9091 → 0.8831 | 0.8874 → 0.8758 | 0.8809 → 0.8777 |
| Red → Green | 1 → 1 | 1 → 1 | 1 → 2 | 1.00 → 1.33 |
| No-Light → Green | 3 → 2 | 1 → 4 | 1 → 1 | 1.67 → 2.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.6458 | 13.6458 | 13.6379 |
| 2–5 m depth RMSE (m) | 0.7398 | 0.7399 | 0.7399 |
| Macro F1 | 0.8924 | 0.8924 | 0.8924 |
| No-Light precision | 0.9776 | 0.9776 | 0.9776 |
| No-Light recall | 0.9944 | 0.9944 | 0.9944 |
| No-Light f1 | 0.9859 | 0.9859 | 0.9859 |
| Green precision | 0.8956 | 0.8956 | 0.8956 |
| Green recall | 0.7460 | 0.7460 | 0.7460 |
| Green f1 | 0.8137 | 0.8137 | 0.8137 |
| Red precision | 0.9350 | 0.9350 | 0.9350 |
| Red recall | 0.8272 | 0.8272 | 0.8272 |
| Red f1 | 0.8777 | 0.8777 | 0.8777 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 2.3333 | 2.3333 | 2.3333 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 7 | 7 | 7 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000683 | 0.138413 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### Discussion
Color profile: fixed saturation ×1.25. TFLite expects RGB float32 after the same fixed preprocessing (resize, color transform, normalize once); the transform is not embedded in the model. Macro F1 0.9057 → 0.8924; angle MAE 13.5340 → 13.6458°; 2–5 m RMSE 0.7453 → 0.7398 m; Green precision 0.9268 → 0.8956, recall 0.7857 → 0.7460; Red→Green 3→4, No-Light→Green 5→7 (total 8→11). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.
