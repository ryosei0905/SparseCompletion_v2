# 2026-12-28-signal-partial-auc-v1

## 日本語

### 目的

RedまたはNo-LightをGreenとする誤判定を減らす。

### 方法

元の交差エントロピーに、Greenと誤りやすい負例の上位10%を使う滑らかなペア損失を重み0.2で追加する。訓練中の過去256スコアを補助的に用いる。これは厳密なpAUC最適化の実装ではなく、その簡易代理損失である。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `partial-auc` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/signal_partial_auc_v1/partial-auc/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 61/84/61。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.9677 | 14.1850 → 12.4885 | 13.8100 → 15.4070 | 13.5340 → 14.2878 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7180 | 0.7519 → 0.7383 | 0.7471 → 0.7211 | 0.7453 → 0.7258 |
| Macro F1 | 0.9039 → 0.8953 | 0.9025 → 0.8937 | 0.9107 → 0.8834 | 0.9057 → 0.8908 |
| No-Light precision | 0.9833 → 0.9723 | 0.9783 → 0.9814 | 0.9783 → 0.9793 | 0.9800 → 0.9776 |
| No-Light recall | 0.9916 → 0.9958 | 0.9968 → 0.9979 | 0.9968 → 0.9926 | 0.9951 → 0.9954 |
| No-Light f1 | 0.9874 → 0.9839 | 0.9875 → 0.9896 | 0.9875 → 0.9859 | 0.9875 → 0.9865 |
| Green precision | 0.9000 → 0.9677 | 0.9375 → 0.9667 | 0.9429 → 0.8857 | 0.9268 → 0.9400 |
| Green recall | 0.8571 → 0.7143 | 0.7143 → 0.6905 | 0.7857 → 0.7381 | 0.7857 → 0.7143 |
| Green f1 | 0.8780 → 0.8219 | 0.8108 → 0.8056 | 0.8571 → 0.8052 | 0.8487 → 0.8109 |
| Red precision | 0.8800 → 0.9565 | 0.9589 → 0.9091 | 0.9571 → 0.8933 | 0.9320 → 0.9196 |
| Red recall | 0.8148 → 0.8148 | 0.8642 → 0.8642 | 0.8272 → 0.8272 | 0.8354 → 0.8354 |
| Red f1 | 0.8462 → 0.8800 | 0.9091 → 0.8861 | 0.8874 → 0.8590 | 0.8809 → 0.8750 |
| Red → Green | 1 → 0 | 1 → 1 | 1 → 1 | 1.00 → 0.67 |
| No-Light → Green | 3 → 1 | 1 → 0 | 1 → 3 | 1.67 → 1.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.2878 | 14.2877 | 14.2853 |
| 2–5 m depth RMSE (m) | 0.7258 | 0.7258 | 0.7257 |
| Macro F1 | 0.8908 | 0.8908 | 0.8908 |
| No-Light precision | 0.9776 | 0.9776 | 0.9776 |
| No-Light recall | 0.9954 | 0.9954 | 0.9954 |
| No-Light f1 | 0.9865 | 0.9865 | 0.9865 |
| Green precision | 0.9400 | 0.9400 | 0.9400 |
| Green recall | 0.7143 | 0.7143 | 0.7143 |
| Green f1 | 0.8109 | 0.8109 | 0.8109 |
| Red precision | 0.9196 | 0.9196 | 0.9196 |
| Red recall | 0.8354 | 0.8354 | 0.8354 |
| Red f1 | 0.8750 | 0.8750 | 0.8750 |
| Red → Green | 0.6667 | 0.6667 | 0.6667 |
| No-Light → Green | 1.3333 | 1.3333 | 1.3333 |
| Red → Green (sum) | 2 | 2 | 2 |
| No-Light → Green (sum) | 4 | 4 | 4 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001265 | 0.186381 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### 考察
Macro F1 0.9057 → 0.8908; angle MAE 13.5340 → 14.2878°; 2–5 m RMSE 0.7453 → 0.7258 m; Green precision 0.9268 → 0.9400, recall 0.7857 → 0.7143; Red→Green 3→2, No-Light→Green 5→4 (total 8→6). 信号F1は悪化、誤Green総数は減少。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習・評価はexit 0で終了した。

## English

### Purpose

Reduce Red or No-Light images predicted as Green.

### Method

Add a smooth pairwise surrogate weighted 0.2 to the original cross entropy, using the top 10% Green-like negatives and up to 256 detached training scores. This is not an exact pAUC optimizer.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `partial-auc` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/signal_partial_auc_v1/partial-auc/<condition>/`. Each seed runs 100 epochs per condition.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 61/84/61; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.9677 | 14.1850 → 12.4885 | 13.8100 → 15.4070 | 13.5340 → 14.2878 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7180 | 0.7519 → 0.7383 | 0.7471 → 0.7211 | 0.7453 → 0.7258 |
| Macro F1 | 0.9039 → 0.8953 | 0.9025 → 0.8937 | 0.9107 → 0.8834 | 0.9057 → 0.8908 |
| No-Light precision | 0.9833 → 0.9723 | 0.9783 → 0.9814 | 0.9783 → 0.9793 | 0.9800 → 0.9776 |
| No-Light recall | 0.9916 → 0.9958 | 0.9968 → 0.9979 | 0.9968 → 0.9926 | 0.9951 → 0.9954 |
| No-Light f1 | 0.9874 → 0.9839 | 0.9875 → 0.9896 | 0.9875 → 0.9859 | 0.9875 → 0.9865 |
| Green precision | 0.9000 → 0.9677 | 0.9375 → 0.9667 | 0.9429 → 0.8857 | 0.9268 → 0.9400 |
| Green recall | 0.8571 → 0.7143 | 0.7143 → 0.6905 | 0.7857 → 0.7381 | 0.7857 → 0.7143 |
| Green f1 | 0.8780 → 0.8219 | 0.8108 → 0.8056 | 0.8571 → 0.8052 | 0.8487 → 0.8109 |
| Red precision | 0.8800 → 0.9565 | 0.9589 → 0.9091 | 0.9571 → 0.8933 | 0.9320 → 0.9196 |
| Red recall | 0.8148 → 0.8148 | 0.8642 → 0.8642 | 0.8272 → 0.8272 | 0.8354 → 0.8354 |
| Red f1 | 0.8462 → 0.8800 | 0.9091 → 0.8861 | 0.8874 → 0.8590 | 0.8809 → 0.8750 |
| Red → Green | 1 → 0 | 1 → 1 | 1 → 1 | 1.00 → 0.67 |
| No-Light → Green | 3 → 1 | 1 → 0 | 1 → 3 | 1.67 → 1.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.2878 | 14.2877 | 14.2853 |
| 2–5 m depth RMSE (m) | 0.7258 | 0.7258 | 0.7257 |
| Macro F1 | 0.8908 | 0.8908 | 0.8908 |
| No-Light precision | 0.9776 | 0.9776 | 0.9776 |
| No-Light recall | 0.9954 | 0.9954 | 0.9954 |
| No-Light f1 | 0.9865 | 0.9865 | 0.9865 |
| Green precision | 0.9400 | 0.9400 | 0.9400 |
| Green recall | 0.7143 | 0.7143 | 0.7143 |
| Green f1 | 0.8109 | 0.8109 | 0.8109 |
| Red precision | 0.9196 | 0.9196 | 0.9196 |
| Red recall | 0.8354 | 0.8354 | 0.8354 |
| Red f1 | 0.8750 | 0.8750 | 0.8750 |
| Red → Green | 0.6667 | 0.6667 | 0.6667 |
| No-Light → Green | 1.3333 | 1.3333 | 1.3333 |
| Red → Green (sum) | 2 | 2 | 2 |
| No-Light → Green (sum) | 4 | 4 | 4 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001265 | 0.186381 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### Discussion
Macro F1 0.9057 → 0.8908; angle MAE 13.5340 → 14.2878°; 2–5 m RMSE 0.7453 → 0.7258 m; Green precision 0.9268 → 0.9400, recall 0.7857 → 0.7143; Red→Green 3→2, No-Light→Green 5→4 (total 8→6). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total improved; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: Training and evaluation returned exit 0.

Related work / 関連研究: https://proceedings.mlr.press/v162/zhu22g.html
