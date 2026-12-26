# 深度：予測入口での距離損失 / Depth loss at predicted entrance

## 日本語

### 目的

アプリで生じた入口距離の過大推定を減らせるか検証する。 対照は補助タスク検証ブランチのmain-only。

### 方法

この追加損失では、欠損が0.001 mに丸められた画素を教師から除外する。既存の深度損失やmain-onlyのマスク処理は変更しない。

既存の深度・4点損失を維持し、予測した手前2点の中点で深度をサンプリングする。教師は正解入口付近の有効センサ深度の中央値。Smooth L1損失を0.5倍で加える。 finalのtrain 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32、同じ検証スコアによる重み選定。GT/pseudo × raw/canonicalを選択できる。テストは重み選定に使わない。他の実験用コードは設定上無効。

### 実行

PowerShellでこのブランチの作業フォルダを開く。事前確認: START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw。学習: START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw。複数条件を指定でき、引数なしは全条件を順に実行する。ユーザーが手動で起動する。保存先は .local/depth_predicted_entrance_v1/。

### 結果

未学習。精度改善は未確認。

### 考察

正解入口付近に有効値が無い物体は対象外。予測点にも勾配が流れるため角度が悪化し得る。

## English

### Purpose

Test whether supervising depth at the predicted entrance reduces positive app distance errors. The control is the saved main-only variant in branch 2026-12-01-auxiliary-task-ablation-v1.

### Method

Add a 0.5-weight Smooth L1 loss between sampled predicted entrance depth and median valid sensor depth near the annotated entrance. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32, and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions can be selected. Test data are excluded from checkpoint selection. Other optional experiment paths are disabled.

### Run

Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw for preflight, or START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions may be specified; no arguments selects all. Training starts manually. Outputs are stored under .local/depth_predicted_entrance_v1/.

### Results

Training has not started; empirical improvement is unknown.

### Discussion

Objects without valid sensor depth are excluded; point gradients may harm angle accuracy.
