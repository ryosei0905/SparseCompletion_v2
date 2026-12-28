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

本学習は未実行です。`--verify` と短いテストは通過しています。学習後に、信号各クラスのprecision・recall・F1、Red/No-Light→Greenの件数、2中点角度MAE、2～5 m深度RMSE、モデル規模を、同条件のmain-onlyと比較します。

### 考察

偽Green数の減少とGreen再現率の低下を両方見る。 測定結果が出るまで精度向上は主張しません。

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

Full training has not started. Input verification and short tests passed. After training, compare per-class precision/recall/F1, Red/No-Light→Green counts, two-midpoint angle MAE, 2–5 m depth RMSE, and model size with the matching main-only run.

### Discussion

Check false Green counts together with Green recall. No improvement is claimed before measurement.

Related work / 関連研究: https://proceedings.mlr.press/v162/zhu22g.html
