# ImVisibleによる信号事前学習 / ImVisible signal pretraining

## 日本語

### 目的
外部の目視済み信号画像を事前学習に使い、少数の自前Red/Greenに対する初期表現を改善できるか調べる。 [bbox・高さなしのmain-only基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と同条件で比較する。

### 方法
目視済みImVisibleのtrainのみ（No-Light 1,468・Red 853・Green 1,332枚）でエンコーダーと信号ヘッドを15エポック事前学習する。その重みだけを移し、深度・4点などのヘッドは基準と同じ初期化でfinalの自前画像を100エポック学習する。外部のvalid/test画像は事前学習に使わない。

共通条件はfinalのtrain 3,727枚・valid 528枚・test 1,074枚、EfficientNet-B0、4段深度デコーダー、bbox・高さなし、batch 32、FP32、100エポック、seed 42/43/44。GT/pseudo × raw/canonicalを選択できる。各条件は対応する保存済みmain-onlyと同じ検証基準で重みを選び、同じtestで比較する。testは学習や重み選択に使用しない。

### 実行
このブランチのフォルダでPowerShellから実行する。学習は手動起動。引数なしは4条件すべて、複数条件も指定可能。

```powershell
.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\\START_CONTROLLED_EXPERIMENT.cmd
```

結果は `.local/signal_imvisible_pretraining_v1/` に保存する。test後に角度MAE、2–5 m深度RMSE、信号macro F1、各クラスのprecision/recall/F1、Red→Green・No-Light→Green件数を比較する。

### 結果
未学習・未評価。コードの入力照合と単体スモークテストのみ実施。精度向上は未確認。

### 考察
このブランチは外部画像を事前学習に追加する効果を単独で検証する。Greenの再現率だけでなく、Red→GreenとNo-Light→Green、Green適合率、角度と深度への影響を併記して採否を判断する。外部画像を用いるため事前学習の計算量は基準より増える。

## English

### Purpose
Test whether signal-only pretraining on reviewed external images improves initialization for the limited own Red/Green data. Compare with the saved [bbox/height-free main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Method
Pretrain the encoder and signal head for 15 epochs on the reviewed ImVisible train split only (1,468 No-Light, 853 Red and 1,332 Green). Transfer only those weights, initialize depth and other heads as in the control, then fine-tune all tasks on the same final split for 100 epochs. External validation/test images are excluded.

Common protocol: final train 3,727, validation 528, test 1,074; EfficientNet-B0, four-stage depth decoder, no bbox or height, batch 32, FP32, 100 epochs, seeds 42/43/44. GT/pseudo × raw/canonical conditions are selectable. Checkpoints use the matching main-only validation reference; the fixed test is used only after selection.

### Run
From PowerShell in this branch, run `.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw` for preflight, or omit `--verify` to train. Multiple conditions may follow `--condition`; no arguments run all four. Training starts only when invoked by the user.

### Results
Not trained or evaluated yet. Input checks and data-free smoke tests only; no accuracy gain is claimed.

### Discussion
Assess false-Green counts from both Red and No-Light, Green precision and recall, classwise F1, angle MAE and near-depth RMSE together. External pretraining adds compute relative to the control.
