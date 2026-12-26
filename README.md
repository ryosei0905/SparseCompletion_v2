# 角度：手前2点の座標損失を重視 / Angle: emphasize near-side points

## 日本語

### 目的

手前側の点2・3の精度を上げると、2中点角度と入口位置が改善するか検証する。 対照は補助タスク検証ブランチのmain-only。

### 方法

4点のL1座標損失で点2・3の重みを2倍にし、平均重みで正規化する。予測ヘッドはmain-onlyと同じ。 finalのtrain 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32、同じ検証スコアによる重み選定。GT/pseudo × raw/canonicalを選択できる。テストは重み選定に使わない。他の実験用コードは設定上無効。

### 実行

PowerShellでこのブランチの作業フォルダを開く。事前確認: START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw。学習: START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw。複数条件を指定でき、引数なしは全条件を順に実行する。ユーザーが手動で起動する。保存先は .local/angle_near_point_weight_v1/。

### 結果

未学習。精度改善は未確認。

### 考察

奥側の点0・1の精度や角度が悪化する可能性がある。

## English

### Purpose

Test whether emphasizing near-side points 2 and 3 improves midpoint angle and entrance position. The control is the saved main-only variant in branch 2026-12-01-auxiliary-task-ablation-v1.

### Method

Double the L1 weights for points 2 and 3, normalized by mean point weight. Retain the prediction head. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32, and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions can be selected. Test data are excluded from checkpoint selection. Other optional experiment paths are disabled.

### Run

Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw for preflight, or START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions may be specified; no arguments selects all. Training starts manually. Outputs are stored under .local/angle_near_point_weight_v1/.

### Results

Training has not started; empirical improvement is unknown.

### Discussion

Far-side point and angle accuracy may deteriorate.
