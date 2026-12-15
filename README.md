# 2中点・直接角度の比較 / Native midpoint and direct-angle comparison

## 日本語 / Japanese

### 目的

角度教師を2中点、直接角度、両方に分けて評価する。

### 方法

固定したfinal分割を使い、検証スコアでseedごとの重みを選んだ。対照との違いと起動オプションは下記の実験手順を参照。 起動ファイルは START_ANGLE_NATIVE.cmd。

### 結果

自前finalテスト1,074枚・seed 42/43/44の平均。保存済み条件は gt/raw, pseudo/raw。「—」は当該出力の値がない構成。

| 条件 / Condition | 構成 / Profile | 対照・学習 / Run origin | 2点角度 MAE (°) | 直接角度 MAE (°) | 2–5 m RMSE (m) | 信号 macro F1 | 全体 RMSE (m) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gt/raw | angle | 本学習 / Trained | — | 14.307 | 0.7293 | 0.9041 | 2.7846 |
| gt/raw | midpoint | 本学習 / Trained | 18.038 | — | 0.7213 | 0.8959 | 2.7856 |
| gt/raw | midpoint-angle | 本学習 / Trained | 17.005 | 13.185 | 0.7321 | 0.8815 | 2.7387 |
| pseudo/raw | angle | 本学習 / Trained | — | 9.745 | 1.3985 | 0.9358 | 2.2625 |
| pseudo/raw | midpoint | 本学習 / Trained | 13.073 | — | 1.4148 | 0.9296 | 2.2648 |
| pseudo/raw | midpoint-angle | 本学習 / Trained | 11.715 | 8.903 | 1.4141 | 0.9378 | 2.2682 |

### 考察

中点と直接角度の併用では、GT/rawの中点由来は17.005°、直接角度は13.185°。予測の経路を分けて比較する。

## English

### Objective

Compare midpoint-only, direct-angle-only, and combined supervision.

### Method

Use the fixed final split and validation-score checkpoint selection by seed. The original protocol below documents the controlled changes and launch options. Launcher START_ANGLE_NATIVE.cmd.

### Results

The table above lists the verified three-seed means on the 1,074-image final test set for gt/raw, pseudo/raw.

### Discussion

The combined GT/raw model had a 17.005° point-derived MAE and a 13.185° direct MAE. These are distinct outputs.

## 学習手順と参照記録 / Training instructions and reference experiments

[日本語](#日本語) | [English](#english)

## 学習手順 / How to train

### 準備 / Prerequisites

PowerShellでこのリポジトリのルートを開きます。CUDAが使えるPCで、Condaの `teacher-training` 環境と [共有データ](DATA_LAYOUT_JA.md) を用意します。起動ファイルはこのリポジトリ内の環境、次に隣の `SparseCompletion_v1` 内の環境を探します。別の場所にある場合は `SPARSECOMPLETION_PYTHON`・`SPARSECOMPLETION_CACHE`、データの場所は `--data-root` で指定できます。

選択した条件のbbox・高さなしの `main-only` 対照を用意します。 対応条件はGT/rawとpseudo/rawです。 `--profile` は `midpoint`、`angle`、`midpoint-angle`、または `all`。単独の角度プロファイルだけなら `--profile angle` を追加します。

Open the repository root in PowerShell on a CUDA-capable machine. Prepare the `teacher-training` Conda environment and the [shared dataset](DATA_LAYOUT_JA.md). The launcher looks for the environment in this repository and then in the sibling `SparseCompletion_v1` directory. Use `SPARSECOMPLETION_PYTHON`, `SPARSECOMPLETION_CACHE`, and `--data-root` for custom locations.

Restore the matched `main-only` controls with bbox and height disabled. Supported conditions are GT/raw and pseudo/raw. Profile choices are `midpoint`, `angle`, `midpoint-angle`, or `all`. Add `--profile angle` to select just the angle profile.

### 切り替えと事前確認 / Switch and verify

実行中の学習が終了してから切り替えてください。 `--verify` ではデータと必要な保存済み結果を照合します。

Wait for any running experiment to finish before switching branches. `--verify` checks the data and required saved results without training.

```powershell
git fetch origin
git switch 2026-12-07-angle-native-geometry-v1
if ($LASTEXITCODE -eq 0) { .\START_ANGLE_NATIVE.cmd --verify --condition gt/raw }
```

### 学習開始 / Start training

事前確認が通ったら、次のうち実行したい範囲のコマンドを1行選びます。各試行は100エポック、seed 42・43・44で実行します。

After preflight passes, choose one command below. Each selected configuration runs for 100 epochs with seeds 42, 43, and 44.

```powershell
.\START_ANGLE_NATIVE.cmd --condition gt/raw # GT/raw の例 / GT/raw example
.\START_ANGLE_NATIVE.cmd --profile midpoint angle --condition gt/raw pseudo/raw # 複数条件 / Multiple conditions
.\START_ANGLE_NATIVE.cmd # 3構成×2条件×3 seed（最大18試行） / three profiles × two conditions × three seeds (up to 18 runs)
```

### 再開と保存先 / Resume and outputs

中断後は同じブランチで同じコマンドを再実行します。保存済みの状態から再開し、同じ設定で完了している条件は再利用します。保存先は `.local/angle_native_geometry_main_only_v1/`。評価は 条件フォルダの `comparison.csv` / `comparison.json` と、プロファイル別の `test_results.csv` で確認できます。

Rerun the same command on the same branch to resume from its saved state. Completed runs with matching settings are reused. Outputs are under `.local/angle_native_geometry_main_only_v1/`. See per-condition `comparison.csv` / `comparison.json` and per-profile `test_results.csv` for the evaluation.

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

GT/raw and Pseudo/raw were evaluated. Comparisons and selected weights are stored in `.local/angle_native_geometry_main_only_v1/`. The results with bbox and camera height are available in [旧実験 / Historical results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height).

### Interpretation

Compare overall and length-stratified angle MAE and P90, near-range depth error, and per-class signal performance on the same test split.

## TFLite変換 / TFLite export

FP32・FP16の変換手順は [TFLite変換](TFLITE_EXPORT.md) を参照してください。
See [TFLite export](TFLITE_EXPORT.md) for FP32 and FP16 conversion.
