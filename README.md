# 格子特徴を使う4点座標と直接角度ヘッド V2 / Spatial-grid four-point head and independent angle V2

## 日本語 / Japanese

### 目的

同じ格子特徴・4点出力で、独立角度ヘッドの追加を比較する。

### 方法

固定したfinal分割を使い、検証スコアでseedごとの重みを選んだ。対照との違いと起動オプションは下記の実験手順を参照。 起動ファイルは START_ANGLE_SPATIAL_GRID.cmd。

### 結果

自前finalテスト1,074枚・seed 42/43/44の平均。保存済み条件は gt/raw。「—」は当該出力の値がない構成。

| 条件 / Condition | 構成 / Profile | 対照・学習 / Run origin | 2点角度 MAE (°) | 直接角度 MAE (°) | 2–5 m RMSE (m) | 信号 macro F1 | 全体 RMSE (m) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gt/raw | grid-angle | 本学習 / Trained | 14.767 | — | 0.7428 | 0.8974 | 2.7533 |
| gt/raw | grid-direct | 本学習 / Trained | 11.875 | 8.557 | 0.7573 | 0.8876 | 2.7629 |

### 考察

直接角度を加えると2点由来MAEは14.767°から11.875°。信号macro F1と近距離RMSEは小幅に悪化した。

## English

### Objective

Compare the same spatial four-point model with and without a direct angle head.

### Method

Use the fixed final split and validation-score checkpoint selection by seed. The original protocol below documents the controlled changes and launch options. Launcher START_ANGLE_SPATIAL_GRID.cmd.

### Results

The table above lists the verified three-seed means on the 1,074-image final test set for gt/raw.

### Discussion

The direct head changed point-angle MAE from 14.767° to 11.875°, with small regressions in near-depth and signal macro F1.

## 学習手順と参照記録 / Training instructions and reference experiments

[日本語](#比較設計) · [English](#experiment-design)

## 比較設計

`2026-12-07-angle-spatial-grid-v1` を起点とする。EfficientNet-B0を共有し、単眼深度・信号状態・横断歩道の有無を同時に学習する。全条件でbboxとカメラ高さを省く。V1と同じ `final` データ、画像前処理、深度先行5エポック、最適化設定を使う。4点V1、中点・直接角度V1、格子V1の対応する保存済み重みを、データと選定基準が一致する条件で比較に使用する。

| プロファイル | 横断歩道の学習内容と損失の重み | 主な対照 |
|---|---|---|
| `grid-angle` | 縦8×横4の格子で補正した4点座標（5.0）、4点由来の角度（0.1） | 4点V1 `angle` と比べ、同じ損失で格子特徴の効果を測る |
| `grid-direct` | `grid-angle` ＋直接角度（1.0） | 同じ格子を使う `grid-angle` と比べ、角度ヘッドの追加効果を測る |

角度の正解は元の4点アノテーションから作る。end 0・1の平均とstart 2・3の平均を結び、画像の水平右を0°、真上を90°とする180°周期の向きを使う。直接角度ヘッドは倍角ベクトルを出力する。学習後は中点由来の角度MAEを全構成で比較し、直接角度MAEがある構成はその値も併記する。角度は中心線長別のMAE・P90、信号はクラス別適合率・再現率・F1、深度は2～5 mのRMSEを比較する。

対照のGT/rawテスト結果は、同じ `final` 1,074枚での3 seed平均。

| 保存済みの構成 | 2中点角度MAE | 直接角度MAE | 2～5 m深度RMSE | 信号macro F1 |
|---|---:|---:|---:|---:|
| main-only（4点） | 13.534° | — | 0.7453 m | 0.9057 |
| 4点V1・角度損失 | 13.082° | — | 0.7302 m | 0.8923 |
| 4点V1・中点損失＋角度損失 | 12.840° | — | 0.7571 m | 0.8996 |
| 2中点V1のみ | 18.038° | — | 0.7213 m | 0.8959 |
| 2中点V1＋直接角度 | 17.005° | 13.185° | 0.7321 m | 0.8815 |
| 格子V1・4点 | 15.908° | — | 0.7430 m | 0.8973 |

The table shows the archived GT/raw controls evaluated on the same 1,074 `final` test images, averaged over three seeds. See the Results section above for the completed GT/raw V2 run. The launcher writes any subsequent condition to the comparison files.

### 実行と保存

このブランチの作業フォルダでPowerShellを開く。

```powershell
.\START_ANGLE_SPATIAL_GRID.cmd --verify
.\START_ANGLE_SPATIAL_GRID.cmd --condition gt/raw
.\START_ANGLE_SPATIAL_GRID.cmd --condition gt/raw pseudo/raw --profile grid-angle grid-direct
.\START_ANGLE_SPATIAL_GRID.cmd
```

`--verify` は構成・データ・対照重みを読み取って確認する。学習は `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` を1つ以上選べる。引数なしは全プロファイルと全4条件。GT/rawのみは最大6回、全条件は最大24回。各回は100エポック、seed 42・43・44、FP32（TF32無効）、自前32枚／更新。再開は同じ引数で実行する。

保存先は主チェックアウトの `.local/angle_spatial_grid_main_only_v2/<条件>/<プロファイル>/`。全エポックの重みと検証履歴を保存し、6～100エポックのうち、中点由来角度MAE、2～5 m深度RMSE、信号macro F1の平均相対改善率が最大の重みを選定する。条件別の `comparison.csv` / `comparison.json` に、保存済みV1と完了済みV2の結果を同じseedで並べる。 `archives.json` に対照の出所を記録する。

GT/rawを主比較とする。canonicalの角度は、予測4点の点順を元のend/startの並びに戻して計算する。保存済みcanonicalの4点モデルもこの方法でテスト値を再測定し、選定時に使った旧基準は `archives.json` に記録する。rawの保存済みテスト値はそのまま使用する。

学習済みGT/rawのV2は上の「結果」に掲載した。追加条件の評価では、同じseedの角度・近距離深度・信号を比較表に出力する。

## Experiment design

`grid-angle` retains V1's zero-initialized 8-by-4 spatial correction to the four-point head and adds derived-angle supervision (0.1) to the coordinate loss (5.0). `grid-direct` adds the same pooled-feature direct-angle head (1.0) used by the four-point V2 branch. The V1 grid is included as the coordinate-only reference. The matched grid pair isolates the contribution of direct angle supervision.

All profiles retain the same main-only tasks: monocular depth, signal classification, and crosswalk presence. Bounding boxes and camera height are disabled. The fixed `final` split, the five-epoch depth warm-up, 100 epochs, seeds 42/43/44, FP32, and the batch size of 32 match V1. Checkpoints use the shared three-task validation score, with the midpoint-derived angle as the primary angle metric. Historical models from the three angle branches are reused when the condition, data, and selection reference match. The optional canonical results use named end/start ordering at test time, with historical checkpoint selection recorded separately.

Pass one or more conditions or profiles to the launcher, or omit arguments to run all of them. Use `--verify` for preflight and the same training command to resume. The comparison files include angle MAE by line length, direct-angle results when available, near-range depth RMSE, and class-level signal metrics.

---

## V1の記録 / Archived V1 instructions

以下の起動例は `2026-12-07-angle-spatial-grid-v1` 用。 The commands below belong to the V1 checkout.

# 縦8×横4の格子を使う4点推定 / Spatial grid for four-point regression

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
