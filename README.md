# エンコーダー：EfficientNet-B1・B2 / EfficientNet-B1/B2 comparison

## 日本語

### 目的

B0より大きいエンコーダーで3タスクの精度が改善するか検証する。 対照は補助タスク検証ブランチのmain-only。

### 方法

main-onlyに対してエンコーダーだけをB1またはB2へ変更する。入力256×512、4段深度デコーダー、損失は維持する。 finalのtrain 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32、同じ検証スコアによる重み選定。GT/pseudo × raw/canonicalを選択できる。テストは重み選定に使わない。他の実験用コードは設定上無効。

### 実行

PowerShellでこのブランチの作業フォルダを開く。事前確認: START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw。学習: START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw。複数条件を指定でき、引数なしは全条件を順に実行する。ユーザーが手動で起動する。保存先は .local/encoder_efficientnet_b1_b2_v1/。

### 結果

学習前の構造確認では、main-onlyからのモデル全体のパラメータ数はB0 5,704,228、B1 8,209,864、B2 9,355,434パラメータ。

未学習。精度改善は未確認。

### 考察

容量と推論時間が増える可能性があり、端末実測が必要。

## English

### Purpose

Test whether B1 or B2 improves all three tasks over the B0 control. The control is the saved main-only variant in branch 2026-12-01-auxiliary-task-ablation-v1.

### Method

Replace only the encoder with B1 or B2; retain 256x512 input, decoder and losses. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32, and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions can be selected. Test data are excluded from checkpoint selection. Other optional experiment paths are disabled.

### Run

Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw for preflight, or START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions may be specified; no arguments selects all. Training starts manually. Outputs are stored under .local/encoder_efficientnet_b1_b2_v1/.

### Results

Before training, parameter counts were measured: B0 has 5,704,228, B1 8,209,864, and B2 9,355,434 parameters.

Training has not started; empirical improvement is unknown.

### Discussion

Size and latency may increase and need device measurement.
