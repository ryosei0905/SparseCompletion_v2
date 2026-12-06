# 2中点・直接角度の比較 / Native midpoint and direct-angle comparison

[日本語](#日本語) | [English](#english)

## 日本語

### 目的

補助タスク検証で得た、bbox・カメラ高さなしの [main-only](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) に揃え、角度の教師・出力の効果を比較する。

### 学習方法

- 全構成で単眼深度・信号状態・横断歩道の有無を学習する。bboxと高さは出力・損失ともに除く。
- 比較する構成は **2中点のみ・直接角度のみ・両方**。4点座標回帰を外し、2中点・直接角度を比較する。直接角度だけの構成は直接角度MAEで検証スコアを算出する。
- `final` の固定分割（3,727／528／1,074枚）、100エポック、seed 42／43／44、FP32、32枚／更新。最初の5エポックは深度のみ。検証の共通スコアで各seedの重みを選ぶ。
- GT/raw、pseudo/raw に対応。対象の `main-only` の保存済み重みを対照に使う。

### 結果

bbox・高さなしの再学習結果は未取得。比較表と選定重みは `.local/angle_native_geometry_main_only_v1/` に出力する。bbox・高さありの実験結果は [旧実験 / Historical results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height) に保存した。

### 考察

角度と長さ帯別のMAE・P90に加え、近距離深度と信号のクラス別精度を同じテストで比較する。旧条件の結果は研究の経緯として参照できる。

## English

### Purpose

Compare angle supervision and outputs on the [main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1).

### Training

- All variants learn monocular depth, signal state, and crosswalk presence. Bounding boxes and camera height are disabled in both outputs and losses.
- Profiles: **midpoint only, direct angle only, and both**. Four-corner regression is replaced by the native geometry heads. The angle-only profile uses direct MAE in checkpoint selection.
- Fixed `final` split (3,727/528/1,074 images), 100 epochs, seeds 42/43/44, FP32, and 32 images per update. The first five epochs train depth. Checkpoint selection uses the shared validation score.
- Supported conditions: GT/raw、pseudo/raw. Each is compared with its saved `main-only` weights.

### Results

Results under the unified setup are pending. Comparisons and selected weights will be written to `.local/angle_native_geometry_main_only_v1/`. The results with bbox and camera height are available in [旧実験 / Historical results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height).

### Interpretation

Compare overall and length-stratified angle MAE and P90, near-range depth error, and per-class signal performance on the same test split.

## 起動 / Launcher

```powershell
.\START_ANGLE_NATIVE.cmd --verify
.\START_ANGLE_NATIVE.cmd --condition gt/raw
```

引数なしで全プロファイル・全対応条件（18試行）。`--profile` と `--condition` を複数選択できる。再実行すると保存済みの状態を使う。

With no arguments, the launcher runs all profiles and supported conditions (18 runs). Multiple profiles and conditions can be selected. Rerunning resumes or reuses saved results.
