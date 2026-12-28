# 2026-12-28-multitask-gradnorm-v1

## 日本語

### 目的

深度・横断歩道・信号の勾配の大きさが偏る影響を検証する。

### 方法

共有エンコーダーの勾配ノルムを用い、3タスク群の学習速度が近づくように重みを更新する。検出開始前の深度単独学習は対照と同じ。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `gradnorm` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/multitask_gradnorm_v1/gradnorm/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果

本学習は未実行です。`--verify` と短いテストは通過しています。学習後に、信号各クラスのprecision・recall・F1、Red/No-Light→Greenの件数、2中点角度MAE、2～5 m深度RMSE、モデル規模を、同条件のmain-onlyと比較します。

### 考察

信号の誤Greenだけでなく角度と近距離深度の変化を同時に確認する。勾配計算が増えるため学習時間も記録する。 測定結果が出るまで精度向上は主張しません。

## English

### Purpose

Test whether unequal depth, crosswalk, and signal gradients hamper learning.

### Method

Measure gradients at the shared encoder and adapt three task-group weights toward similar training rates. Keep the initial depth-only phase unchanged.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `gradnorm` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/multitask_gradnorm_v1/gradnorm/<condition>/`. Each seed runs 100 epochs per condition.

### Results

Full training has not started. Input verification and short tests passed. After training, compare per-class precision/recall/F1, Red/No-Light→Green counts, two-midpoint angle MAE, 2–5 m depth RMSE, and model size with the matching main-only run.

### Discussion

Inspect false Green decisions, angle, near-depth error, and extra training time together. No improvement is claimed before measurement.

Related work / 関連研究: https://proceedings.mlr.press/v80/chen18a.html
