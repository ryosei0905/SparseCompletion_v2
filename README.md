# 深度：5段デコーダー / Five-stage depth decoder

## 日本語

### 目的

最終の双線形拡大に代えて入力解像度で学習する段を追加し、近距離の境界が改善するか検証する。 対照は補助タスク検証ブランチのmain-only。

### 方法

B0、信号・4点ヘッドと損失を維持し、深度デコーダーの最後にRGBを合流させる5段目を追加する。 finalのtrain 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32、同じ検証スコアによる重み選定。GT/pseudo × raw/canonicalを選択できる。テストは重み選定に使わない。他の実験用コードは設定上無効。

### 実行

PowerShellでこのブランチの作業フォルダを開く。事前確認: START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw。学習: START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw。複数条件を指定でき、引数なしは全条件を順に実行する。ユーザーが手動で起動する。保存先は .local/depth_five_stage_decoder_v1/。

### 結果

学習前の構造確認では、main-onlyからのモデル全体のパラメータ数は5,704,228 → 5,705,868（+1,640）。

未学習。精度改善は未確認。

### 考察

計算量とメモリが増える。2～5 mのRMSE、入口距離、推論時間を評価する。

## English

### Purpose

Test whether a trainable full-resolution decoder stage improves near-depth boundaries. The control is the saved main-only variant in branch 2026-12-01-auxiliary-task-ablation-v1.

### Method

Add a fifth decoder stage with RGB skip, preserving B0, other heads and losses. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32, and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions can be selected. Test data are excluded from checkpoint selection. Other optional experiment paths are disabled.

### Run

Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw for preflight, or START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions may be specified; no arguments selects all. Training starts manually. Outputs are stored under .local/depth_five_stage_decoder_v1/.

### Results

Before training, parameter counts were measured: 5,704,228 to 5,705,868 parameters (+1,640).

Training has not started; empirical improvement is unknown.

### Discussion

Compute and memory rise; compare 2-5 m RMSE, entrance error and latency.
