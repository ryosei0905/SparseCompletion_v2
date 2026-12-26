# 信号：危険な青判定への損失 / Signal: false-Green penalty

## 日本語

### 目的

[main-only 基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)に対し、赤信号または信号なしを青と判定する誤りを減らせるか検証する。

### 方法

エンコーダー、深度デコーダー、4点ヘッド、信号ヘッド、データ分割、画像サイズ、学習順、重み選定はmain-onlyと同じ。信号の通常の交差エントロピーに、Red・No-Lightの画像で予測Green確率を抑える損失を0.5倍で追加する。クラスごとに平均してから2クラスを平均し、No-Lightの枚数に引きずられないようにする。推論モデルのパラメータ数は変わらない。

共通条件：`final` のtrain 3,727、valid 528、test 1,074枚。100エポック、seed 42/43/44、FP32、batch 32。GT/pseudo × raw/canonicalを選択可能。各条件は対応するmain-onlyの保存済み結果と比較する。テストセットは重み選定に使用しない。

### 実行

PowerShellでこのブランチの作業フォルダに移動してから実行する。`--verify` は入力の照合だけで学習しない。引数なしは4条件すべてを順に実行する。学習は手動で開始する。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\START_CONTROLLED_EXPERIMENT.cmd
```

保存先は `.local/signal_cost_sensitive_v1/`。各条件の `main_only_comparison.json` に対照との差を記録する。

### 結果

未学習。実装とGT/rawの事前確認のみ完了。精度改善は未確認。

### 考察

Greenの誤判定を直接抑える仮説だが、Greenの再現率も下がる可能性がある。Red→GreenとNo-Light→Greenの件数、各クラスのprecision・recall・F1を主に確認する。

## English

### Purpose

Test whether an explicit false-Green penalty reduces Red→Green and No-Light→Green errors against the saved [main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Method

Keep the encoder, depth decoder, four-point head, signal head, split, resolution, schedule, and checkpoint rule unchanged. Add a 0.5-weight penalty on predicted Green probability for Red and No-Light samples, averaging the two classes separately. The inference parameter count is unchanged. The fixed `final` split has 3,727 train, 528 validation and 1,074 test images. Use 100 epochs, seeds 42/43/44, FP32 and batch 32. All four GT/pseudo × raw/canonical conditions are selectable; each is paired with its matching main-only result. The test set is excluded from checkpoint selection.

### Run

Run `START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw` for preflight or `START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw` to train. Multiple conditions may follow `--condition`; no arguments selects all four. Training starts only when the user runs the command. Outputs are stored under `.local/signal_cost_sensitive_v1/`.

### Results

Training has not been started. Only implementation and GT/raw preflight have passed; empirical improvement is unknown.

### Discussion

The penalty may lower Green recall. Evaluate Red→Green and No-Light→Green counts and per-class precision, recall and F1.
