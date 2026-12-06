# 縦8×横4の格子を使う4点推定 / Spatial grid for four-point regression

[日本語](#日本語) | [English](#english)

## 日本語

### 目的

移入元の4点推定に画像内の位置の手掛かりを追加すると、横断歩道の4点と2中点角度が改善するかを調べる。対照は、移入元の全体平均を引き継いだ [補助タスク検証の main-only](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) の保存済み重み。

### 学習方法

| 項目 | 対照 | 今回 |
| --- | --- | --- |
| 4点ヘッドへの入力 | EfficientNet-B0の最終段を全体平均 | 同じ最終段を縦8×横4に区画別平均し、既存の4点出力に格子特徴からの補正を追加 |
| 出力と損失 | 単眼深度・信号状態・横断歩道の有無・4点座標。bbox・高さなし | 同じ。追加の角度・中点損失は使用しない |
| 条件 | GT/raw、GT/canonical、pseudo/raw、pseudo/canonical | 対応する条件・seedの結果と比較 |

512×256入力に対し、同じ最終段の16×8特徴マップを8×4に平均する。1×1畳み込みで各区画を16チャネルに圧縮し、並べた区画特徴から4点の座標ロジットに補正量を加える。補正の最終層はゼロ初期化。元の出力を再現する状態から始める。増加する学習パラメータは21,504個。

同じ `final` 固定分割、各100エポック、seed 42／43／44、FP32（TF32無効）、自前32枚／更新。最初の5エポックは深度だけを学習する。pseudoは従来の深度教師を訓練分だけに使用する。検証上の2中点角度MAE、2～5 m深度RMSE、信号macro F1から共通スコアで重みを選ぶ。

### 結果

格子ありの本学習は未実施。以下は保存済み対照のテスト3 seed平均。

| 条件 | 2中点角度MAE (°) | 2～5 m深度RMSE (m) | 信号macro F1 |
| --- | ---: | ---: | ---: |
| GT/raw | 13.534 | 0.745 | 0.9057 |
| GT/canonical | 15.927 | 0.737 | 0.8840 |
| pseudo/raw | 9.386 | 1.401 | 0.9410 |
| pseudo/canonical | 11.416 | 1.407 | 0.9350 |

### 考察

同じ条件・seedで格子ありと対照を比較し、格子特徴の追加で、4点誤差や角度MAEが改善するかを調べる。正解線の長さ3帯（32 px未満、32〜64 px未満、64 px以上）のMAE・P90と、近距離深度・信号クラス別指標も併記する。

## English

### Purpose

Test whether preserving image position improves corner localization and the angle derived from the four corners. The matched controls are the saved [main-only ablation models](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1), which use global average pooling.

### Training

The grid branch pools the same final EfficientNet-B0 feature map into 8 rows by 4 columns. A 1×1 convolution reduces each cell to 16 channels. Flattened grid features produce a residual added to the original corner logits. The last residual layer starts at zero, preserving the initial baseline outputs. The grid adds 21,504 parameters.

Depth, signal state, crosswalk presence, four-corner regression, and their losses are shared with the control. Both models omit bbox and camera height and use the four-corner coordinate loss without auxiliary angle or midpoint supervision.

The four conditions are GT/raw, GT/canonical, pseudo/raw, and pseudo/canonical. Each runs for 100 epochs with seeds 42/43/44, FP32 with TF32 disabled, 32 in-house images per update, and the same `final` split. Checkpoints use the shared validation score combining midpoint-derived angle MAE, 2–5 m depth RMSE, and signal macro F1.

### Results

Grid training is pending. The table above lists the saved three-seed means of the matched controls in angle, near-range depth, and signal macro F1.

### Interpretation

The paired comparison measures the effect of adding the spatial grid to the four-point head. Evaluate corner and angle errors, MAE and P90 by target line length, near-range depth, and signal metrics by class.

## 起動 / Launcher

```powershell
.\START_ANGLE_SPATIAL_GRID.cmd --verify
.\START_ANGLE_SPATIAL_GRID.cmd --condition gt/raw
.\START_ANGLE_SPATIAL_GRID.cmd --condition gt/raw pseudo/raw
.\START_ANGLE_SPATIAL_GRID.cmd
```

引数なしまたは `--condition all` で4条件×3 seedの12試行。結果は `.local/angle_spatial_grid_main_only_v1/<条件>/` の `comparison.csv` と `comparison.json` に保存する。同じコマンドで再開できる。

No arguments or `--condition all` selects all four conditions (12 runs). Results and paired deltas are written to `comparison.csv` and `comparison.json` under `.local/angle_spatial_grid_main_only_v1/<condition>/`. Rerun the same command to resume.
