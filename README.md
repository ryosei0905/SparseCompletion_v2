# 空間注意による信号分類 / Spatial-attention signal head

## 日本語

### 目的
信号位置の正解座標を増やさずに、画像内の重要な領域へ信号分類を集中させる。 [bbox・高さなしのmain-only基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と同条件で比較する。

### 方法
信号ヘッドのみを変更し、中間特徴の各位置に重みを予測してsoftmaxで正規化し、重み付き和から3クラスを出力する。位置ラベルや追加の教師損失は使用しない。

共通条件はfinalのtrain 3,727枚・valid 528枚・test 1,074枚、EfficientNet-B0、4段深度デコーダー、bbox・高さなし、batch 32、FP32、100エポック、seed 42/43/44。GT/pseudo × raw/canonicalを選択できる。各条件は対応する保存済みmain-onlyと同じ検証基準で重みを選び、同じtestで比較する。testは学習や重み選択に使用しない。

### 実行
このブランチのフォルダでPowerShellから実行する。学習は手動起動。引数なしは4条件すべて、複数条件も指定可能。

```powershell
.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\\START_CONTROLLED_EXPERIMENT.cmd
```

結果は `.local/signal_spatial_attention_v1/` に保存する。test後に角度MAE、2–5 m深度RMSE、信号macro F1、各クラスのprecision/recall/F1、Red→Green・No-Light→Green件数を比較する。

### 結果
未学習・未評価。コードの入力照合と単体スモークテストのみ実施。精度向上は未確認。

### 考察
このブランチは指定した信号学習手法を単独で検証する。Greenの再現率だけでなく、Red→GreenとNo-Light→Green、Green適合率、角度と深度への影響を併記して採否を判断する。

## English

### Purpose
Focus signal classification on informative image regions without new location annotations. Compare with the saved [bbox/height-free main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Method
Change only the signal head. Predict normalized spatial weights over an intermediate feature map and classify its weighted feature sum. No location labels or extra supervision are used.

Common protocol: final train 3,727, validation 528, test 1,074; EfficientNet-B0, four-stage depth decoder, no bbox or height, batch 32, FP32, 100 epochs, seeds 42/43/44. GT/pseudo × raw/canonical conditions are selectable. Checkpoints use the matching main-only validation reference; the fixed test is used only after selection.

### Run
From PowerShell in this branch, run `.\\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw` for preflight, or omit `--verify` to train. Multiple conditions may follow `--condition`; no arguments run all four. Training starts only when invoked by the user.

### Results
Not trained or evaluated yet. Input checks and data-free smoke tests only; no accuracy gain is claimed.

### Discussion
Assess false-Green counts from both Red and No-Light, Green precision and recall, classwise F1, angle MAE and near-depth RMSE together.
