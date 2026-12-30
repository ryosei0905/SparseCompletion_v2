# 2026-12-29-signal-white-balance-augmentation-v1

## 日本語

### 目的

日光などで信号機の色が薄く見える条件に対し、学習時のホワイトバランス変動の効果を同条件のmain-onlyと比較する。

### 方法

撮影条件によるRGBの色味の変化に対する耐性を検証する。補正は学習時のみ適用し、検証・テストは元画像を使用する。 256×512のRGB画像に補正を行う。深度、横断歩道アノテーション、信号ラベルは変更しない。bboxと高さは出力しない。モデル構造、finalの分割、batch 32、FP32、100エポック、seed 42/43/44、検証セットでの重み選定とテスト評価はmain-onlyに揃える。GT/pseudo × raw/canonicalを選べる。設定値は `color_processing.py` に記録する。

### 実行方法

対象ブランチのフォルダで実行する。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定可能。引数なしでは4条件すべてを順番に実行する。結果は `.local/signal_white_balance_augmentation_v1/white-balance/<条件>/` に保存する。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 80/72/64。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.3847 | 14.1850 → 13.6917 | 13.8100 → 15.2834 | 13.5340 → 14.1199 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7233 | 0.7519 → 0.7428 | 0.7471 → 0.7532 | 0.7453 → 0.7398 |
| Macro F1 | 0.9039 → 0.8741 | 0.9025 → 0.8887 | 0.9107 → 0.8933 | 0.9057 → 0.8854 |
| No-Light precision | 0.9833 → 0.9722 | 0.9783 → 0.9753 | 0.9783 → 0.9743 | 0.9800 → 0.9739 |
| No-Light recall | 0.9916 → 0.9926 | 0.9968 → 0.9968 | 0.9968 → 0.9958 | 0.9951 → 0.9951 |
| No-Light f1 | 0.9874 → 0.9823 | 0.9875 → 0.9860 | 0.9875 → 0.9849 | 0.9875 → 0.9844 |
| Green precision | 0.9000 → 0.8649 | 0.9375 → 0.9394 | 0.9429 → 0.9429 | 0.9268 → 0.9157 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.7381 | 0.7857 → 0.7857 | 0.7857 → 0.7619 |
| Green f1 | 0.8780 → 0.8101 | 0.8108 → 0.8267 | 0.8571 → 0.8571 | 0.8487 → 0.8313 |
| Red precision | 0.8800 → 0.9242 | 0.9589 → 0.9275 | 0.9571 → 0.9254 | 0.9320 → 0.9257 |
| Red recall | 0.8148 → 0.7531 | 0.8642 → 0.7901 | 0.8272 → 0.7654 | 0.8354 → 0.7695 |
| Red f1 | 0.8462 → 0.8299 | 0.9091 → 0.8533 | 0.8874 → 0.8378 | 0.8809 → 0.8404 |
| Red → Green | 1 → 3 | 1 → 1 | 1 → 1 | 1.00 → 1.67 |
| No-Light → Green | 3 → 2 | 1 → 1 | 1 → 1 | 1.67 → 1.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.1199 | 14.1200 | 14.1242 |
| 2–5 m depth RMSE (m) | 0.7398 | 0.7398 | 0.7398 |
| Macro F1 | 0.8854 | 0.8854 | 0.8854 |
| No-Light precision | 0.9739 | 0.9739 | 0.9739 |
| No-Light recall | 0.9951 | 0.9951 | 0.9951 |
| No-Light f1 | 0.9844 | 0.9844 | 0.9844 |
| Green precision | 0.9157 | 0.9157 | 0.9157 |
| Green recall | 0.7619 | 0.7619 | 0.7619 |
| Green f1 | 0.8313 | 0.8313 | 0.8313 |
| Red precision | 0.9257 | 0.9257 | 0.9257 |
| Red recall | 0.7695 | 0.7695 | 0.7695 |
| Red f1 | 0.8404 | 0.8404 | 0.8404 |
| Red → Green | 1.6667 | 1.6667 | 1.6667 |
| No-Light → Green | 1.3333 | 1.3333 | 1.3333 |
| Red → Green (sum) | 5 | 5 | 5 |
| No-Light → Green (sum) | 4 | 4 | 4 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000854 | 0.412601 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### 考察
色処理条件：学習時のみRGBゲイン0.9–1.1。ランダム補正は学習時のみ適用し、検証・テスト・変換後推論では通常のRGB前処理を使う。Macro F1 0.9057 → 0.8854; angle MAE 13.5340 → 14.1199°; 2–5 m RMSE 0.7453 → 0.7398 m; Green precision 0.9268 → 0.9157, recall 0.7857 → 0.7619; Red→Green 3→5, No-Light→Green 5→4 (total 8→9). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

## English

### Purpose

Compare Training-only white-balance variation with the matching main-only control for signal colors washed out by bright scenes.

### Method

Randomize each RGB channel gain from 0.9 to 1.1 on train images. Apply the variation only in training, leaving validation and test images unchanged. Processing keeps a 256×512 RGB input. Depth and annotation targets remain unchanged. The model omits bbox and height. The final split, batch 32, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test evaluation match main-only. GT/pseudo × raw/canonical are selectable. Exact values are in `color_processing.py`.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions can be specified together. No arguments run all four conditions. Outputs are in `.local/signal_white_balance_augmentation_v1/white-balance/<condition>/`.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 80/72/64; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.3847 | 14.1850 → 13.6917 | 13.8100 → 15.2834 | 13.5340 → 14.1199 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7233 | 0.7519 → 0.7428 | 0.7471 → 0.7532 | 0.7453 → 0.7398 |
| Macro F1 | 0.9039 → 0.8741 | 0.9025 → 0.8887 | 0.9107 → 0.8933 | 0.9057 → 0.8854 |
| No-Light precision | 0.9833 → 0.9722 | 0.9783 → 0.9753 | 0.9783 → 0.9743 | 0.9800 → 0.9739 |
| No-Light recall | 0.9916 → 0.9926 | 0.9968 → 0.9968 | 0.9968 → 0.9958 | 0.9951 → 0.9951 |
| No-Light f1 | 0.9874 → 0.9823 | 0.9875 → 0.9860 | 0.9875 → 0.9849 | 0.9875 → 0.9844 |
| Green precision | 0.9000 → 0.8649 | 0.9375 → 0.9394 | 0.9429 → 0.9429 | 0.9268 → 0.9157 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.7381 | 0.7857 → 0.7857 | 0.7857 → 0.7619 |
| Green f1 | 0.8780 → 0.8101 | 0.8108 → 0.8267 | 0.8571 → 0.8571 | 0.8487 → 0.8313 |
| Red precision | 0.8800 → 0.9242 | 0.9589 → 0.9275 | 0.9571 → 0.9254 | 0.9320 → 0.9257 |
| Red recall | 0.8148 → 0.7531 | 0.8642 → 0.7901 | 0.8272 → 0.7654 | 0.8354 → 0.7695 |
| Red f1 | 0.8462 → 0.8299 | 0.9091 → 0.8533 | 0.8874 → 0.8378 | 0.8809 → 0.8404 |
| Red → Green | 1 → 3 | 1 → 1 | 1 → 1 | 1.00 → 1.67 |
| No-Light → Green | 3 → 2 | 1 → 1 | 1 → 1 | 1.67 → 1.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.1199 | 14.1200 | 14.1242 |
| 2–5 m depth RMSE (m) | 0.7398 | 0.7398 | 0.7398 |
| Macro F1 | 0.8854 | 0.8854 | 0.8854 |
| No-Light precision | 0.9739 | 0.9739 | 0.9739 |
| No-Light recall | 0.9951 | 0.9951 | 0.9951 |
| No-Light f1 | 0.9844 | 0.9844 | 0.9844 |
| Green precision | 0.9157 | 0.9157 | 0.9157 |
| Green recall | 0.7619 | 0.7619 | 0.7619 |
| Green f1 | 0.8313 | 0.8313 | 0.8313 |
| Red precision | 0.9257 | 0.9257 | 0.9257 |
| Red recall | 0.7695 | 0.7695 | 0.7695 |
| Red f1 | 0.8404 | 0.8404 | 0.8404 |
| Red → Green | 1.6667 | 1.6667 | 1.6667 |
| No-Light → Green | 1.3333 | 1.3333 | 1.3333 |
| Red → Green (sum) | 5 | 5 | 5 |
| No-Light → Green (sum) | 4 | 4 | 4 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000854 | 0.412601 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### Discussion
Color profile: training-only RGB gains 0.9–1.1. Random augmentation is training-only; validation, test and exported inference use ordinary RGB preprocessing. Macro F1 0.9057 → 0.8854; angle MAE 13.5340 → 14.1199°; 2–5 m RMSE 0.7453 → 0.7398 m; Green precision 0.9268 → 0.9157, recall 0.7857 → 0.7619; Red→Green 3→5, No-Light→Green 5→4 (total 8→9). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.
