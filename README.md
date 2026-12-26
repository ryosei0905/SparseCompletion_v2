# 信号：中間特徴を使う識別ヘッド / Signal head with intermediate features

## 日本語

### 目的

小さな歩行者信号の情報が最終特徴の全体平均で失われるかを検証する。 対照は補助タスク検証ブランチのmain-only。

### 方法

信号ヘッドだけにエンコーダーの中間段3つの全体平均を連結して入力する。その他のヘッドと損失はmain-onlyと同じ。 finalのtrain 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32、同じ検証スコアによる重み選定。GT/pseudo × raw/canonicalを選択できる。テストは重み選定に使わない。他の実験用コードは設定上無効。

### 実行

PowerShellでこのブランチの作業フォルダを開く。事前確認: START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw。学習: START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw。複数条件を指定でき、引数なしは全条件を順に実行する。ユーザーが手動で起動する。保存先は .local/signal_multiscale_head_v1/。

### 結果

学習前の構造確認では、main-onlyからのモデル全体のパラメータ数は5,704,228 → 5,825,316（+2.1%）。

未学習。精度改善は未確認。

### 考察

パラメータ数と推論時間が増える可能性がある。Greenの誤判定と再現率を確認する。

## English

### Purpose

Test whether intermediate encoder features improve recognition of small pedestrian signals. The control is the saved main-only variant in branch 2026-12-01-auxiliary-task-ablation-v1.

### Method

Concatenate global averages of three encoder stages for the signal head; retain other heads and losses. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32, and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions can be selected. Test data are excluded from checkpoint selection. Other optional experiment paths are disabled.

### Run

Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw for preflight, or START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions may be specified; no arguments selects all. Training starts manually. Outputs are stored under .local/signal_multiscale_head_v1/.

### Results

Before training, parameter counts were measured: 5,704,228 to 5,825,316 parameters (+2.1%).

Training has not started; empirical improvement is unknown.

### Discussion

Parameters and latency may increase. Inspect false-Green errors and Green recall.
