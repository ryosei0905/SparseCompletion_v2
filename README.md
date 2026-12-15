# 縦8×横4の格子を使う4点推定 / Spatial grid for four-point regression

## 日本語 / Japanese

### 目的

縦8×横4の格子特徴で位置情報を保持する4点回帰を試す。

### 方法

固定したfinal分割を使い、検証スコアでseedごとの重みを選んだ。対照との違いと起動オプションは下記の実験手順を参照。 起動ファイルは START_ANGLE_SPATIAL_GRID.cmd。

### 結果

自前finalテスト1,074枚・seed 42/43/44の平均。保存済み条件は gt/raw, pseudo/raw。「—」は当該出力の値がない構成。

| 条件 / Condition | 構成 / Profile | 対照・学習 / Run origin | 2点角度 MAE (°) | 直接角度 MAE (°) | 2–5 m RMSE (m) | 信号 macro F1 | 全体 RMSE (m) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gt/raw | spatial-grid | 本学習 / Trained | 15.908 | — | 0.7430 | 0.8973 | 2.7793 |
| pseudo/raw | spatial-grid | 本学習 / Trained | 10.677 | — | 1.4072 | 0.9391 | 2.2632 |

### 考察

GT/rawの格子ありは15.908°で、main-onlyの13.534°に対して角度は悪化した。

## English

### Objective

Test an 8×4 spatial pooling grid for four-point regression.

### Method

Use the fixed final split and validation-score checkpoint selection by seed. The original protocol below documents the controlled changes and launch options. Launcher START_ANGLE_SPATIAL_GRID.cmd.

### Results

The table above lists the verified three-seed means on the 1,074-image final test set for gt/raw, pseudo/raw.

### Discussion

The GT/raw grid scored 15.908° against 13.534° for main-only.

## 学習手順と参照記録 / Training instructions and reference experiments

[日本語](#日本語) | [English](#english)

## 学習手順 / How to train

### 準備 / Prerequisites

PowerShellでこのリポジトリのルートを開きます。CUDAが使えるPCで、Condaの `teacher-training` 環境と [共有データ](DATA_LAYOUT_JA.md) を用意します。起動ファイルはこのリポジトリ内の環境、次に隣の `SparseCompletion_v1` 内の環境を探します。別の場所にある場合は `SPARSECOMPLETION_PYTHON`・`SPARSECOMPLETION_CACHE`、データの場所は `--data-root` で指定できます。

選択した条件の `main-only` 対照を用意します。格子ヘッド1構成で、GT/raw・GT/canonical・pseudo/raw・pseudo/canonicalを選択できます。

Open the repository root in PowerShell on a CUDA-capable machine. Prepare the `teacher-training` Conda environment and the [shared dataset](DATA_LAYOUT_JA.md). The launcher looks for the environment in this repository and then in the sibling `SparseCompletion_v1` directory. Use `SPARSECOMPLETION_PYTHON`, `SPARSECOMPLETION_CACHE`, and `--data-root` for custom locations.

Restore the matched `main-only` control for each selected condition. The single spatial-grid profile supports all four GT/pseudo × raw/canonical conditions.

### 切り替えと事前確認 / Switch and verify

実行中の学習が終了してから切り替えてください。 `--verify` ではデータと必要な保存済み結果を照合します。

Wait for any running experiment to finish before switching branches. `--verify` checks the data and required saved results without training.

```powershell
git fetch origin
git switch 2026-12-07-angle-spatial-grid-v1
if ($LASTEXITCODE -eq 0) { .\START_ANGLE_SPATIAL_GRID.cmd --verify --condition gt/raw }
```

### 学習開始 / Start training

事前確認が通ったら、次のうち実行したい範囲のコマンドを1行選びます。各試行は100エポック、seed 42・43・44で実行します。

After preflight passes, choose one command below. Each selected configuration runs for 100 epochs with seeds 42, 43, and 44.

```powershell
.\START_ANGLE_SPATIAL_GRID.cmd --condition gt/raw # GT/raw の例 / GT/raw example
.\START_ANGLE_SPATIAL_GRID.cmd --condition gt/raw pseudo/raw # 複数条件 / Multiple conditions
.\START_ANGLE_SPATIAL_GRID.cmd # 4条件×3 seed（最大12試行） / four conditions × three seeds (up to 12 runs)
```

### 再開と保存先 / Resume and outputs

中断後は同じブランチで同じコマンドを再実行します。保存済みの状態から再開し、同じ設定で完了している条件は再利用します。保存先は `.local/angle_spatial_grid_main_only_v1/`。評価は 条件フォルダの `comparison.csv` / `comparison.json` と `spatial-grid/` 以下の選定重み で確認できます。

Rerun the same command on the same branch to resume from its saved state. Completed runs with matching settings are reused. Outputs are under `.local/angle_spatial_grid_main_only_v1/`. See per-condition `comparison.csv` / `comparison.json` and selected weights under `spatial-grid/` for the evaluation.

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

格子ありのGT/raw・Pseudo/rawを評価済み。以下は保存済み対照のテスト3 seed平均。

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

GT/raw and Pseudo/raw grid evaluation is complete. The table above lists the saved three-seed means of the matched controls in angle, near-range depth, and signal macro F1.

### Interpretation

The paired comparison measures the effect of adding the spatial grid to the four-point head. Evaluate corner and angle errors, MAE and P90 by target line length, near-range depth, and signal metrics by class.

## TFLite変換 / TFLite export

FP32・FP16の変換手順は [TFLite変換](TFLITE_EXPORT.md) を参照してください。
See [TFLite export](TFLITE_EXPORT.md) for FP32 and FP16 conversion.
