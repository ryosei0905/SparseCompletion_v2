# 2026-12-28-signal-supervised-contrastive-v1

## 日本語

### 目的

少数のRed・Greenの特徴を分離し、危険な誤判定を減らせるか検証する。

### 方法

既存の信号特徴256次元に教師あり対照損失を重み0.1で追加する。温度0.1、訓練中の過去256特徴を使用し、クラスごとに平均する。推論時の出力層は対照と同じ。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `supervised-contrastive` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/signal_supervised_contrastive_v1/supervised-contrastive/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果

本学習は未実行です。`--verify` と短いテストは通過しています。学習後に、信号各クラスのprecision・recall・F1、Red/No-Light→Greenの件数、2中点角度MAE、2～5 m深度RMSE、モデル規模を、同条件のmain-onlyと比較します。

### 考察

Greenへの誤分類が減ってもRed・Green再現率が悪化しないか確認する。 測定結果が出るまで精度向上は主張しません。

## English

### Purpose

Test whether better separation of scarce Red and Green examples reduces unsafe errors.

### Method

Add a class-balanced supervised contrastive loss of weight 0.1 on the existing 256-dimensional signal feature, using temperature 0.1 and a 256-feature training memory. Inference outputs are unchanged.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `supervised-contrastive` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/signal_supervised_contrastive_v1/supervised-contrastive/<condition>/`. Each seed runs 100 epochs per condition.

### Results

Full training has not started. Input verification and short tests passed. After training, compare per-class precision/recall/F1, Red/No-Light→Green counts, two-midpoint angle MAE, 2–5 m depth RMSE, and model size with the matching main-only run.

### Discussion

Check false Green counts and per-class recall together. No improvement is claimed before measurement.

Related work / 関連研究: https://arxiv.org/abs/2004.11362
