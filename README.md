# 2026-12-28-signal-imvisible-mixing-hard-negative-v1

## 日本語

### 目的

外部信号画像の混合と自前の危険な誤判定への重点学習を両立できるか検証する。

### 方法

自前画像32枚と、目視済みImVisible訓練画像16枚（No-Light 8・Red 4・Green 4）を同じエンコーダー通過バッチに入れる。外部画像には信号損失のみを重み0.5で与える。同時に、自前Red・No-Lightの難例上位25%へ重み0.5の追加損失を与える。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `imvisible-mixing-hard-negative` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/signal_imvisible_mixing_hard_negative_v1/imvisible-mixing-hard-negative/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果

本学習は未実行です。`--verify` と短いテストは通過しています。学習後に、信号各クラスのprecision・recall・F1、Red/No-Light→Greenの件数、2中点角度MAE、2～5 m深度RMSE、モデル規模を、同条件のmain-onlyと比較します。

### 考察

main-only、混合単独、難例学習単独と比較し、自前・外部のクラス別指標と偽Green数を確認する。 測定結果が出るまで精度向上は主張しません。

## English

### Purpose

Test external signal supervision together with extra focus on unsafe mistakes in final images.

### Method

Pass 32 final images and 16 reviewed ImVisible train images (8 No-Light, 4 Red, 4 Green) through one encoder batch. Apply only signal loss to external images at weight 0.5, and add weight 0.5 to the hardest 25% final Red/No-Light examples.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `imvisible-mixing-hard-negative` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/signal_imvisible_mixing_hard_negative_v1/imvisible-mixing-hard-negative/<condition>/`. Each seed runs 100 epochs per condition.

### Results

Full training has not started. Input verification and short tests passed. After training, compare per-class precision/recall/F1, Red/No-Light→Green counts, two-midpoint angle MAE, 2–5 m depth RMSE, and model size with the matching main-only run.

### Discussion

Compare with main-only and both individual interventions, reporting per-class metrics and false Green counts on both test sets. No improvement is claimed before measurement.
