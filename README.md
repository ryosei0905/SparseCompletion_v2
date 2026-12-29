# 2026-12-28-signal-pretraining-hard-negative-v1

## 日本語

### 目的

事前学習のGreen再現率と難例学習の偽Green削減を両立できるか検証する。

### 方法

目視済みImVisibleの訓練画像だけで信号を15エポック事前学習し、信号関連の重みを移す。その後、自前finalで100エポック学習し、Red・No-Lightの難例上位25%へ重み0.5の追加損失を与える。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `pretraining-hard-negative` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/signal_pretraining_hard_negative_v1/pretraining-hard-negative/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 70/73/80。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.4812 | 14.1850 → 13.3438 | 13.8100 → 13.1864 | 13.5340 → 13.3371 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7427 | 0.7519 → 0.7483 | 0.7471 → 0.7478 | 0.7453 → 0.7463 |
| Macro F1 | 0.9039 → 0.9243 | 0.9025 → 0.9286 | 0.9107 → 0.9015 | 0.9057 → 0.9181 |
| No-Light precision | 0.9833 → 0.9844 | 0.9783 → 0.9813 | 0.9783 → 0.9723 | 0.9800 → 0.9793 |
| No-Light recall | 0.9916 → 0.9926 | 0.9968 → 0.9958 | 0.9968 → 0.9947 | 0.9951 → 0.9944 |
| No-Light f1 | 0.9874 → 0.9885 | 0.9875 → 0.9885 | 0.9875 → 0.9834 | 0.9875 → 0.9868 |
| Green precision | 0.9000 → 0.9444 | 0.9375 → 1.0000 | 0.9429 → 0.9444 | 0.9268 → 0.9630 |
| Green recall | 0.8571 → 0.8095 | 0.7143 → 0.7857 | 0.7857 → 0.8095 | 0.7857 → 0.8016 |
| Green f1 | 0.8780 → 0.8718 | 0.8108 → 0.8800 | 0.8571 → 0.8718 | 0.8487 → 0.8745 |
| Red precision | 0.8800 → 0.9241 | 0.9589 → 0.9474 | 0.9571 → 0.9538 | 0.9320 → 0.9418 |
| Red recall | 0.8148 → 0.9012 | 0.8642 → 0.8889 | 0.8272 → 0.7654 | 0.8354 → 0.8519 |
| Red f1 | 0.8462 → 0.9125 | 0.9091 → 0.9172 | 0.8874 → 0.8493 | 0.8809 → 0.8930 |
| Red → Green | 1 → 1 | 1 → 0 | 1 → 0 | 1.00 → 0.33 |
| No-Light → Green | 3 → 1 | 1 → 0 | 1 → 2 | 1.67 → 1.00 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.3371 | 13.3371 | 13.3325 |
| 2–5 m depth RMSE (m) | 0.7463 | 0.7463 | 0.7463 |
| Macro F1 | 0.9181 | 0.9181 | 0.9181 |
| No-Light precision | 0.9793 | 0.9793 | 0.9793 |
| No-Light recall | 0.9944 | 0.9944 | 0.9944 |
| No-Light f1 | 0.9868 | 0.9868 | 0.9868 |
| Green precision | 0.9630 | 0.9630 | 0.9630 |
| Green recall | 0.8016 | 0.8016 | 0.8016 |
| Green f1 | 0.8745 | 0.8745 | 0.8745 |
| Red precision | 0.9418 | 0.9418 | 0.9418 |
| Red recall | 0.8519 | 0.8519 | 0.8519 |
| Red f1 | 0.8930 | 0.8930 | 0.8930 |
| Red → Green | 0.3333 | 0.3333 | 0.3333 |
| No-Light → Green | 1.0000 | 1.0000 | 1.0000 |
| Red → Green (sum) | 1 | 1 | 1 |
| No-Light → Green (sum) | 3 | 3 | 3 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000620 | 0.198648 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

ImVisibleのレビュー済み訓練分割のみ（3,653枚：Red 853、Green 1,332、No-Light 1,468）。各seed15エポック（計45）とソース・重みのSHA256を確認。encoder、キーポイント・物体性にも共有されるhead_feat、light_headを転移し、キーポイント・物体性の出力層は直接事前学習していない。外部の検証・test画像は事前学習・重み選択に用いず、元の訓練分割と検証分割で本学習・重み選択を実施。

#### 単独手法との比較と外部固定test

保存済みの単独手法と対応するGT/raw条件を比較した（利用可能な場合）。探索的な比較である。外部ImVisibleの固定test（1,044枚：No-Light 420、Green 380、Red 244）は自前testと分離し、検証セットによる重み選定後にのみ評価した。外部参照CSVは選定重みの既存PyTorch集計・混同行列から再計算して作成したもので、再学習はしていない。mean行の誤検出件数は3 seed合計。

| GT/raw model | Macro F1 | Angle MAE (deg) | 2-5m RMSE (m) | Green P/R/F1 | Red->Green | NL->Green |
|---|---:|---:|---:|---:|---:|---:|
| main-only | 0.9057 | 13.5340 | 0.7453 | 0.9268/0.7857/0.8487 | 3 | 5 |
| pretraining_only | 0.9098 | 14.2291 | 0.7674 | 0.9203/0.8175/0.8656 | 4 | 5 |
| hard_negative_only | 0.9143 | 13.8987 | 0.7337 | 0.9518/0.7540/0.8399 | 1 | 4 |
| Combined | 0.9181 | 13.3371 | 0.7463 | 0.9630/0.8016/0.8745 | 1 | 3 |

| Runtime / seed | Macro F1 | Accuracy | NL P/R/F1 | Green P/R/F1 | Red P/R/F1 | Red->Green | NL->Green |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch / 42 | 0.8147 | 0.8132 | 0.7140/0.9214/0.8046 | 0.9517/0.7263/0.8239 | 0.8774/0.7623/0.8158 | 1 | 13 |
| PyTorch / 43 | 0.7827 | 0.7826 | 0.6795/0.9238/0.7830 | 0.9373/0.6684/0.7803 | 0.8663/0.7172/0.7848 | 4 | 13 |
| PyTorch / 44 | 0.7967 | 0.7969 | 0.6890/0.9286/0.7911 | 0.9606/0.7053/0.8134 | 0.8744/0.7131/0.7856 | 0 | 11 |
| PyTorch / mean | 0.7980 | 0.7976 | 0.6942/0.9246/0.7929 | 0.9499/0.7000/0.8059 | 0.8727/0.7309/0.7954 | 5 (sum) | 37 (sum) |
| FP32 / 42 | 0.8147 | 0.8132 | 0.7140/0.9214/0.8046 | 0.9517/0.7263/0.8239 | 0.8774/0.7623/0.8158 | 1 | 13 |
| FP32 / 43 | 0.7827 | 0.7826 | 0.6795/0.9238/0.7830 | 0.9373/0.6684/0.7803 | 0.8663/0.7172/0.7848 | 4 | 13 |
| FP32 / 44 | 0.7967 | 0.7969 | 0.6890/0.9286/0.7911 | 0.9606/0.7053/0.8134 | 0.8744/0.7131/0.7856 | 0 | 11 |
| FP32 / mean | 0.7980 | 0.7976 | 0.6942/0.9246/0.7929 | 0.9499/0.7000/0.8059 | 0.8727/0.7309/0.7954 | 5 (sum) | 37 (sum) |
| FP16 / 42 | 0.8147 | 0.8132 | 0.7140/0.9214/0.8046 | 0.9517/0.7263/0.8239 | 0.8774/0.7623/0.8158 | 1 | 13 |
| FP16 / 43 | 0.7827 | 0.7826 | 0.6795/0.9238/0.7830 | 0.9373/0.6684/0.7803 | 0.8663/0.7172/0.7848 | 4 | 13 |
| FP16 / 44 | 0.7949 | 0.7950 | 0.6866/0.9286/0.7895 | 0.9603/0.7000/0.8097 | 0.8744/0.7131/0.7856 | 0 | 11 |
| FP16 / mean | 0.7975 | 0.7969 | 0.6934/0.9246/0.7924 | 0.9498/0.6982/0.8047 | 0.8727/0.7309/0.7954 | 5 (sum) | 37 (sum) |

### 考察
単独手法に比べ、併用でmacro F1・角度MAE・Green F1が改善した。事前学習のみよりGreen recallは1.59ポイント低い一方、Hard Negativeのみより4.76ポイント高い。深度はHard Negativeのみより悪化し、main-onlyとほぼ同等。外部testのGreen recallは70.00%、誤Greenは42件（3 seed合計）であり、実環境への一般化・安全性は未確認。外部testの対照モデルとの直接比較は実施していない。

ImVisibleのレビュー済み訓練分割のみ（3,653枚：Red 853、Green 1,332、No-Light 1,468）。各seed15エポック（計45）とソース・重みのSHA256を確認。encoder、キーポイント・物体性にも共有されるhead_feat、light_headを転移し、キーポイント・物体性の出力層は直接事前学習していない。外部の検証・test画像は事前学習・重み選択に用いず、元の訓練分割と検証分割で本学習・重み選択を実施。

Macro F1 0.9057 → 0.9181; angle MAE 13.5340 → 13.3371°; 2–5 m RMSE 0.7453 → 0.7463 m; Green precision 0.9268 → 0.9630, recall 0.7857 → 0.8016; Red→Green 3→1, No-Light→Green 5→3 (total 8→4). 信号F1は改善、誤Green総数は減少。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習・評価はexit 0で終了した。

## English

### Purpose

Test whether the recall benefit of pretraining and false-Green reduction from hard examples combine.

### Method

Pretrain the signal path for 15 epochs on reviewed ImVisible training images, transfer its weights, then train on final for 100 epochs with a 0.5 penalty on the hardest 25% Red/No-Light examples.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `pretraining-hard-negative` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/signal_pretraining_hard_negative_v1/pretraining-hard-negative/<condition>/`. Each seed runs 100 epochs per condition.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 70/73/80; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.4812 | 14.1850 → 13.3438 | 13.8100 → 13.1864 | 13.5340 → 13.3371 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7427 | 0.7519 → 0.7483 | 0.7471 → 0.7478 | 0.7453 → 0.7463 |
| Macro F1 | 0.9039 → 0.9243 | 0.9025 → 0.9286 | 0.9107 → 0.9015 | 0.9057 → 0.9181 |
| No-Light precision | 0.9833 → 0.9844 | 0.9783 → 0.9813 | 0.9783 → 0.9723 | 0.9800 → 0.9793 |
| No-Light recall | 0.9916 → 0.9926 | 0.9968 → 0.9958 | 0.9968 → 0.9947 | 0.9951 → 0.9944 |
| No-Light f1 | 0.9874 → 0.9885 | 0.9875 → 0.9885 | 0.9875 → 0.9834 | 0.9875 → 0.9868 |
| Green precision | 0.9000 → 0.9444 | 0.9375 → 1.0000 | 0.9429 → 0.9444 | 0.9268 → 0.9630 |
| Green recall | 0.8571 → 0.8095 | 0.7143 → 0.7857 | 0.7857 → 0.8095 | 0.7857 → 0.8016 |
| Green f1 | 0.8780 → 0.8718 | 0.8108 → 0.8800 | 0.8571 → 0.8718 | 0.8487 → 0.8745 |
| Red precision | 0.8800 → 0.9241 | 0.9589 → 0.9474 | 0.9571 → 0.9538 | 0.9320 → 0.9418 |
| Red recall | 0.8148 → 0.9012 | 0.8642 → 0.8889 | 0.8272 → 0.7654 | 0.8354 → 0.8519 |
| Red f1 | 0.8462 → 0.9125 | 0.9091 → 0.9172 | 0.8874 → 0.8493 | 0.8809 → 0.8930 |
| Red → Green | 1 → 1 | 1 → 0 | 1 → 0 | 1.00 → 0.33 |
| No-Light → Green | 3 → 1 | 1 → 0 | 1 → 2 | 1.67 → 1.00 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.3371 | 13.3371 | 13.3325 |
| 2–5 m depth RMSE (m) | 0.7463 | 0.7463 | 0.7463 |
| Macro F1 | 0.9181 | 0.9181 | 0.9181 |
| No-Light precision | 0.9793 | 0.9793 | 0.9793 |
| No-Light recall | 0.9944 | 0.9944 | 0.9944 |
| No-Light f1 | 0.9868 | 0.9868 | 0.9868 |
| Green precision | 0.9630 | 0.9630 | 0.9630 |
| Green recall | 0.8016 | 0.8016 | 0.8016 |
| Green f1 | 0.8745 | 0.8745 | 0.8745 |
| Red precision | 0.9418 | 0.9418 | 0.9418 |
| Red recall | 0.8519 | 0.8519 | 0.8519 |
| Red f1 | 0.8930 | 0.8930 | 0.8930 |
| Red → Green | 0.3333 | 0.3333 | 0.3333 |
| No-Light → Green | 1.0000 | 1.0000 | 1.0000 |
| Red → Green (sum) | 1 | 1 | 1 |
| No-Light → Green (sum) | 3 | 3 | 3 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000620 | 0.198648 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

ImVisible reviewed training split only (3,653 images: Red 853, Green 1,332, No-Light 1,468); all 15 epochs per seed (45 total), source and checkpoint SHA256 verified. The encoder, shared head_feat projection (also used by the keypoint and objectness heads), and light_head were transferred; their keypoint/objectness output layers were not directly pretrained. No external validation/test images were used for pretraining or weight selection. Final training used the original train split and selection the original validation split.

#### Component comparison and external held-out test

Single-change controls are matched saved results (if available); comparisons are exploratory. The external ImVisible test (1,044 images: No-Light 420, Green 380, Red 244) is separate from the original fixed test and was evaluated only after validation-based weight selection. The external reference CSV was derived from the validated PyTorch summary/confusion matrices for the selected checkpoints; it does not involve new training. Counts in mean rows are totals across seeds.

| GT/raw model | Macro F1 | Angle MAE (deg) | 2-5m RMSE (m) | Green P/R/F1 | Red->Green | NL->Green |
|---|---:|---:|---:|---:|---:|---:|
| main-only | 0.9057 | 13.5340 | 0.7453 | 0.9268/0.7857/0.8487 | 3 | 5 |
| pretraining_only | 0.9098 | 14.2291 | 0.7674 | 0.9203/0.8175/0.8656 | 4 | 5 |
| hard_negative_only | 0.9143 | 13.8987 | 0.7337 | 0.9518/0.7540/0.8399 | 1 | 4 |
| Combined | 0.9181 | 13.3371 | 0.7463 | 0.9630/0.8016/0.8745 | 1 | 3 |

| Runtime / seed | Macro F1 | Accuracy | NL P/R/F1 | Green P/R/F1 | Red P/R/F1 | Red->Green | NL->Green |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch / 42 | 0.8147 | 0.8132 | 0.7140/0.9214/0.8046 | 0.9517/0.7263/0.8239 | 0.8774/0.7623/0.8158 | 1 | 13 |
| PyTorch / 43 | 0.7827 | 0.7826 | 0.6795/0.9238/0.7830 | 0.9373/0.6684/0.7803 | 0.8663/0.7172/0.7848 | 4 | 13 |
| PyTorch / 44 | 0.7967 | 0.7969 | 0.6890/0.9286/0.7911 | 0.9606/0.7053/0.8134 | 0.8744/0.7131/0.7856 | 0 | 11 |
| PyTorch / mean | 0.7980 | 0.7976 | 0.6942/0.9246/0.7929 | 0.9499/0.7000/0.8059 | 0.8727/0.7309/0.7954 | 5 (sum) | 37 (sum) |
| FP32 / 42 | 0.8147 | 0.8132 | 0.7140/0.9214/0.8046 | 0.9517/0.7263/0.8239 | 0.8774/0.7623/0.8158 | 1 | 13 |
| FP32 / 43 | 0.7827 | 0.7826 | 0.6795/0.9238/0.7830 | 0.9373/0.6684/0.7803 | 0.8663/0.7172/0.7848 | 4 | 13 |
| FP32 / 44 | 0.7967 | 0.7969 | 0.6890/0.9286/0.7911 | 0.9606/0.7053/0.8134 | 0.8744/0.7131/0.7856 | 0 | 11 |
| FP32 / mean | 0.7980 | 0.7976 | 0.6942/0.9246/0.7929 | 0.9499/0.7000/0.8059 | 0.8727/0.7309/0.7954 | 5 (sum) | 37 (sum) |
| FP16 / 42 | 0.8147 | 0.8132 | 0.7140/0.9214/0.8046 | 0.9517/0.7263/0.8239 | 0.8774/0.7623/0.8158 | 1 | 13 |
| FP16 / 43 | 0.7827 | 0.7826 | 0.6795/0.9238/0.7830 | 0.9373/0.6684/0.7803 | 0.8663/0.7172/0.7848 | 4 | 13 |
| FP16 / 44 | 0.7949 | 0.7950 | 0.6866/0.9286/0.7895 | 0.9603/0.7000/0.8097 | 0.8744/0.7131/0.7856 | 0 | 11 |
| FP16 / mean | 0.7975 | 0.7969 | 0.6934/0.9246/0.7924 | 0.9498/0.6982/0.8047 | 0.8727/0.7309/0.7954 | 5 (sum) | 37 (sum) |

### Discussion
The combination improved macro F1, point-angle MAE and Green F1 relative to either component alone. Green recall was 1.59 percentage points below pretraining alone but 4.76 points above hard-negative mining alone. Depth worsened relative to hard-negative mining alone and was nearly unchanged against main-only. On the external test, Green recall was 70.00% with 42 false-Green predictions across seeds; real-world generalization and safety remain unverified. No direct external-test control comparison was performed.

ImVisible reviewed training split only (3,653 images: Red 853, Green 1,332, No-Light 1,468); all 15 epochs per seed (45 total), source and checkpoint SHA256 verified. The encoder, shared head_feat projection (also used by the keypoint and objectness heads), and light_head were transferred; their keypoint/objectness output layers were not directly pretrained. No external validation/test images were used for pretraining or weight selection. Final training used the original train split and selection the original validation split.

Macro F1 0.9057 → 0.9181; angle MAE 13.5340 → 13.3371°; 2–5 m RMSE 0.7453 → 0.7463 m; Green precision 0.9268 → 0.9630, recall 0.7857 → 0.8016; Red→Green 3→1, No-Light→Green 5→3 (total 8→4). Macro F1 improved, angle MAE improved, depth worsened. False-Green total improved; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: Training and evaluation returned exit 0.
