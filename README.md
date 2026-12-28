# 2026-12-28-multitask-famo-v1

## 日本語

### 目的

勾配をタスク別に計算せず、損失改善量から学習の偏りを調整できるか検証する。

### 方法

深度・横断歩道・信号の3タスク損失をFAMOで重み付けし、更新前後の損失変化から重みを更新する。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `famo` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/multitask_famo_v1/famo/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果

本学習は未実行です。`--verify` と短いテストは通過しています。学習後に、信号各クラスのprecision・recall・F1、Red/No-Light→Greenの件数、2中点角度MAE、2～5 m深度RMSE、モデル規模を、同条件のmain-onlyと比較します。

### 考察

GradNormと同じ3タスクを評価し、精度に加えて学習時間を比較する。 測定結果が出るまで精度向上は主張しません。

## English

### Purpose

Test loss-change-based balancing without per-task gradient computation.

### Method

Apply FAMO to depth, crosswalk, and signal losses and update the task logits from before/after loss changes.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `famo` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/multitask_famo_v1/famo/<condition>/`. Each seed runs 100 epochs per condition.

### Results

Full training has not started. Input verification and short tests passed. After training, compare per-class precision/recall/F1, Red/No-Light→Green counts, two-midpoint angle MAE, 2–5 m depth RMSE, and model size with the matching main-only run.

### Discussion

Compare all three task metrics and training time with the fixed-weight control. No improvement is claimed before measurement.

Related work / 関連研究: https://github.com/Cranial-XIX/FAMO
