# 危険な誤判定を対象にした難例学習 / Online hard-negative mining

## 日本語

### 目的
Red・No-LightをGreenと誤判定しやすい訓練画像に学習を集中させる。 [bbox・高さなしのmain-only基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と同条件で比較する。

### 方法
通常の3クラス交差エントロピーを保持する。各訓練バッチのRedとNo-Lightを別々にGreen予測確率で順位付けし、各クラス上位25%の交差エントロピーをクラス平均して0.5倍で加える。選別に検証・テスト画像を使わない。

共通条件はfinalのtrain 3,727枚・valid 528枚・test 1,074枚、EfficientNet-B0、4段深度デコーダー、bbox・高さなし、batch 32、FP32、100エポック、seed 42/43/44。GT/pseudo × raw/canonicalを選択できる。各条件は対応する保存済みmain-onlyと同じ検証基準で重みを選び、同じtestで比較する。testは学習や重み選択に使用しない。

### 実行
このブランチのフォルダでPowerShellから実行する。学習は手動起動。引数なしは4条件すべて、複数条件も指定可能。

```powershell
.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\\START_CONTROLLED_EXPERIMENT.cmd
```

結果は `.local/signal_hard_negative_mining_v1/` に保存する。test後に角度MAE、2–5 m深度RMSE、信号macro F1、各クラスのprecision/recall/F1、Red→Green・No-Light→Green件数を比較する。

### 結果
未学習・未評価。コードの入力照合と単体スモークテストのみ実施。精度向上は未確認。

### 考察
このブランチは指定した信号学習手法を単独で検証する。Greenの再現率だけでなく、Red→GreenとNo-Light→Green、Green適合率、角度と深度への影響を併記して採否を判断する。

## English

### Purpose
Focus training on Red and No-Light examples that are currently prone to false Green predictions. Compare with the saved [bbox/height-free main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Method
Keep the ordinary three-class cross-entropy. In each training batch, rank Red and No-Light separately by predicted Green probability, take the top 25% of each class, average their CE losses and add the result at weight 0.5. Validation and test images are never mined.

Common protocol: final train 3,727, validation 528, test 1,074; EfficientNet-B0, four-stage depth decoder, no bbox or height, batch 32, FP32, 100 epochs, seeds 42/43/44. GT/pseudo × raw/canonical conditions are selectable. Checkpoints use the matching main-only validation reference; the fixed test is used only after selection.

### Run
From PowerShell in this branch, run `.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw` for preflight, or omit `--verify` to train. Multiple conditions may follow `--condition`; no arguments run all four. Training starts only when invoked by the user.

### Results
Not trained or evaluated yet. Input checks and data-free smoke tests only; no accuracy gain is claimed.

### Discussion
Assess false-Green counts from both Red and No-Light, Green precision and recall, classwise F1, angle MAE and near-depth RMSE together.
