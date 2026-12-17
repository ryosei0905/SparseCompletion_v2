# 2中点と直接角度ヘッド V2 / Two midpoints and an independent angle head V2

## 日本語 / Japanese

### 目的

2中点座標と中点由来の角度を教師とし、独立角度ヘッドの寄与を測る。

### 方法

固定したfinal分割を使い、検証スコアでseedごとの重みを選んだ。対照との違いと起動オプションは下記の実験手順を参照。 起動ファイルは START_ANGLE_NATIVE.cmd。

### 結果

自前finalテスト1,074枚・seed 42/43/44の平均。保存済み条件は gt/raw。「—」は当該出力の値がない構成。

| 条件 / Condition | 構成 / Profile | 対照・学習 / Run origin | 2点角度 MAE (°) | 直接角度 MAE (°) | 2–5 m RMSE (m) | 信号 macro F1 | 全体 RMSE (m) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gt/raw | midpoint-derived | 本学習 / Trained | 13.642 | — | 0.7497 | 0.9037 | 2.7953 |
| gt/raw | midpoint-derived-direct | 本学習 / Trained | 12.720 | 8.946 | 0.7152 | 0.9016 | 2.8088 |

### 考察

直接角度を加えると、2点角度MAEは13.642°から12.720°、近距離RMSEは0.7497 mから0.7152 mに改善し、信号macro F1は0.9037から0.9016に変化した。

## English

### Objective

Test the independent angle head with midpoint coordinates and a derived-angle loss.

### Method

Use the fixed final split and validation-score checkpoint selection by seed. The original protocol below documents the controlled changes and launch options. Launcher START_ANGLE_NATIVE.cmd.

### Results

The table above lists the verified three-seed means on the 1,074-image final test set for gt/raw.

### Discussion

Adding the direct head improved point-angle MAE from 13.642° to 12.720° and near-depth RMSE from 0.7497 m to 0.7152 m, while macro F1 changed from 0.9037 to 0.9016.

## 学習手順と参照記録 / Training instructions and reference experiments

[日本語](#比較設計) · [English](#experiment-design)

## 比較設計

`2026-12-07-angle-native-geometry-v1` を起点とする。EfficientNet-B0を共有し、単眼深度・信号状態・横断歩道の有無を同時に学習する。全条件でbboxとカメラ高さを省く。V1と同じ `final` データ、画像前処理、深度先行5エポック、最適化設定を使う。4点V1、中点・直接角度V1、格子V1の対応する保存済み重みを、データと選定基準が一致する条件で比較に使用する。

| プロファイル | 横断歩道の学習内容と損失の重み | 主な対照 |
|---|---|---|
| `midpoint-derived` | 2中点の座標（5.0）、2中点由来の角度（0.1） | 4点V1 `angle` と比べ、4点から2中点の直接推定への変更を測る |
| `midpoint-derived-direct` | `midpoint-derived` ＋直接角度（1.0） | 同じ2中点を使う `midpoint-derived` と比べ、角度ヘッドの追加効果を測る |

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
.\START_ANGLE_NATIVE.cmd --verify
.\START_ANGLE_NATIVE.cmd --condition gt/raw
.\START_ANGLE_NATIVE.cmd --condition gt/raw pseudo/raw --profile midpoint-derived midpoint-derived-direct
.\START_ANGLE_NATIVE.cmd
```

`--verify` は構成・データ・対照重みを読み取って確認する。学習は `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` を1つ以上選べる。引数なしは全プロファイルと全4条件。GT/rawのみは最大6回、全条件は最大24回。各回は100エポック、seed 42・43・44、FP32（TF32無効）、自前32枚／更新。再開は同じ引数で実行する。

保存先は主チェックアウトの `.local/angle_native_geometry_main_only_v2/<条件>/<プロファイル>/`。全エポックの重みと検証履歴を保存し、6～100エポックのうち、中点由来角度MAE、2～5 m深度RMSE、信号macro F1の平均相対改善率が最大の重みを選定する。条件別の `comparison.csv` / `comparison.json` に、保存済みV1と完了済みV2の結果を同じseedで並べる。 `archives.json` に対照の出所を記録する。

GT/rawを主比較とする。canonicalの角度は、予測4点の点順を元のend/startの並びに戻して計算する。保存済みcanonicalの4点モデルもこの方法でテスト値を再測定し、選定時に使った旧基準は `archives.json` に記録する。rawの保存済みテスト値はそのまま使用する。

学習済みGT/rawのV2は上の「結果」に掲載した。追加条件の評価では、同じseedの角度・近距離深度・信号を比較表に出力する。

## Experiment design

`midpoint-derived` learns the two named midpoint coordinates directly (5.0), with a loss on their derived line orientation (0.1). `midpoint-derived-direct` adds independent direct-angle supervision (1.0). The first comparison is against V1 `angle` with four-point coordinates and the same derived-angle loss. The second is the matched midpoint pair.

All profiles retain the same main-only tasks: monocular depth, signal classification, and crosswalk presence. Bounding boxes and camera height are disabled. The fixed `final` split, the five-epoch depth warm-up, 100 epochs, seeds 42/43/44, FP32, and the batch size of 32 match V1. Checkpoints use the shared three-task validation score, with the midpoint-derived angle as the primary angle metric. Historical models from the three angle branches are reused when the condition, data, and selection reference match. The optional canonical results use named end/start ordering at test time, with historical checkpoint selection recorded separately.

Pass one or more conditions or profiles to the launcher, or omit arguments to run all of them. Use `--verify` for preflight and the same training command to resume. The comparison files include angle MAE by line length, direct-angle results when available, near-range depth RMSE, and class-level signal metrics.

---

## V1の記録 / Archived V1 instructions

以下の起動例は `2026-12-07-angle-native-geometry-v1` 用。 The commands below belong to the V1 checkout.

# 2中点・直接角度の比較 / Native midpoint and direct-angle comparison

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
