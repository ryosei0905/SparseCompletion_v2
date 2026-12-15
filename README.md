# 距離帯別RMSEの比較 / Depth loss with zoned RMSE

[日本語](#日本語) | [English](#english)

## 日本語

### 目的

[補助タスク比較の `main-only`](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)（bbox・カメラ高さなし）を対照に、距離帯別RMSEを深度損失に加える効果を調べる。実用上重視する2～5 mの改善幅と、横断歩道角度・信号識別への影響を評価する。

### 方法

既存の深度損失に `0.25 × 距離帯別RMSE` を加えた。0.5～5 m、5～10 m、10～20 mのうち有効画素がある帯を画像ごとに等重みで平均し、対象画像間で平均する。下端を含み、上端を除く。元の深度欠損マスク、モデル構成、データ分割、共通の検証スコアによる重み選定を対照に合わせた。GTはセンサ深度、Pseudoは既存の擬似深度を訓練時の教師に使う。

EfficientNet-B0、標準深度デコーダー、4点回帰、深度のみの最初の5エポックという構成。各条件はseed 42・43・44で各100エポック、FP32、バッチ32。自前の `final` は訓練3,727枚・検証528枚・テスト1,074枚。

### 結果

**実行済みはGT/rawの3 seedのみ。** GT/canonical・Pseudo/raw・Pseudo/canonicalは実行可能で、評価待ち。検証で採用したエポックは、seed 42・43・44の順に、対照が72・69・79、帯別RMSEありが72・73・73。以下は同じテストセットでの3 seed平均。差は「帯別RMSEあり − 対照」。

| 指標 | main-only | 帯別RMSEあり | 差 |
| --- | ---: | ---: | ---: |
| 全体深度RMSE (m) ↓ | 2.764849 | 2.699780 | −0.065069 |
| 0.5～5 m深度RMSE (m) ↓ | 0.764469 | 0.757456 | −0.007012 |
| 2～5 m深度RMSE (m) ↓ | 0.745333 | 0.735448 | −0.009885 |
| 5～10 m深度RMSE (m) ↓ | 1.897800 | 1.866275 | −0.031525 |
| 10～20 m深度RMSE (m) ↓ | 5.365949 | 5.211160 | −0.154789 |
| 2中点角度MAE (°) ↓ | 13.533969 | 14.500816 | +0.966846 |
| 正解中心線32 px以上の角度MAE (°) ↓ | 11.884737 | 12.797217 | +0.912480 |
| 信号macro F1 ↑ | 0.905678 | 0.889519 | −0.016158 |

| 信号クラス | 対照の適合率 / 再現率 / F1 | 帯別RMSEありの適合率 / 再現率 / F1 |
| --- | --- | --- |
| No-Light（951枚） | 0.9800 / 0.9951 / 0.9875 | 0.9753 / 0.9958 / 0.9854 |
| Red（81枚） | 0.9320 / 0.8354 / 0.8809 | 0.9426 / 0.8148 / 0.8740 |
| Green（42枚） | 0.9268 / 0.7857 / 0.8487 | 0.9201 / 0.7222 / 0.8091 |

| seed | 2～5 m深度RMSE差 (m) | 2中点角度MAE差 (°) | 信号macro F1差 |
| --- | ---: | ---: | ---: |
| 42 | +0.007674 | +1.613491 | −0.007821 |
| 43 | −0.027785 | +0.292150 | +0.004229 |
| 44 | −0.009543 | +0.994897 | −0.044883 |

### 考察

全体深度と10～20 mのRMSEは全seedで改善した。2～5 mの改善は平均約1.0 cmで、seed 42では約0.8 cm悪化した。今回は各帯を等重みで扱うため、近距離の精度改善に特化した比較は別途必要になる。角度は全seedで悪化し、正解中心線が32 px以上の対象に絞っても平均0.91°悪化した。信号ではGreenの再現率が6.35ポイント低下し、テスト画像42枚に対するGreen→No-Lightの誤分類がseed平均で7.0枚から10.0枚に増えた。近距離の小幅な改善と角度・信号の低下を踏まえ、GT/rawの統合候補には現時点で採用せず、`main-only` を維持する。

### 学習手順

```powershell
.\START_DEPTH_ZONED_RMSE.cmd --verify --condition all
.\START_DEPTH_ZONED_RMSE.cmd --condition all
.\START_DEPTH_ZONED_RMSE.cmd --condition gt/raw pseudo/raw
```

引数なしではGT/rawを学習する。全4条件の新規学習は12 seed分。中断後は同じ起動引数で再開できる。各条件の `.local/depth_zoned_rmse_main_only_v1/<条件>/comparison.csv` と `comparison.json` にseed別の差と3 seed平均を出力する。

## English

### Objective

Measure how adding a zoned depth RMSE term to the archived bbox-free, height-free [`main-only` control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) affects depth at 2–5 m, crosswalk orientation, and signal classification.

### Method

Add `0.25 × zoned RMSE` to SoftDelta. Compute RMSE over occupied bands of 0.5–5, 5–10, and 10–20 m, average the bands equally within each image, and then average the eligible images. Keep the control’s original sensor mask, model, final split, and validation checkpoint rule. Use EfficientNet-B0, the standard depth decoder, four-corner regression, and five depth-only warm-up epochs. Each condition uses seeds 42/43/44, 100 epochs per seed, FP32, and batch size 32. The shared final split contains 3,727 training, 528 validation, and 1,074 test images.

### Results

GT/raw completed all three seeds. GT/canonical, Pseudo/raw, and Pseudo/canonical are available for training and awaiting evaluation. The matched test means were 2.764849 → 2.699780 m for overall depth RMSE, 0.745333 → 0.735448 m for 2–5 m RMSE, and 5.365949 → 5.211160 m for 10–20 m RMSE. Orientation MAE rose from 13.533969° to 14.500816°, and signal macro F1 fell from 0.905678 to 0.889519. The Japanese section includes the full paired, distance-band, and per-class tables.

### Discussion

Overall depth RMSE and 10–20 m RMSE improved for all three seeds. The nearer 2–5 m band improved by about 1 cm on average and regressed for seed 42. Orientation regressed for all seeds, and the subset with reference centerlines of at least 32 pixels also regressed. Green recall fell by 6.35 percentage points. These GT/raw results support retaining `main-only` as the integration candidate.

### How to train

Run `START_DEPTH_ZONED_RMSE.cmd` for GT/raw, or append `--condition all` for all four conditions. Add `--verify` to check the selected controls without training. Rerun the same command to resume. Paired outputs are saved under `.local/depth_zoned_rmse_main_only_v1/<condition>/`.

# bboxとカメラ高さの補助タスク検証 / Bounding box and camera height ablation

[日本語](#日本語の学習記録) | [English](#training-summary-in-english)

## 学習手順 / How to train

### 準備 / Prerequisites

PowerShellでこのリポジトリのルートを開きます。CUDAが使えるPCで、Condaの `teacher-training` 環境と [共有データ](DATA_LAYOUT_JA.md) を用意します。起動ファイルはこのリポジトリ内の環境、次に隣の `SparseCompletion_v1` 内の環境を探します。別の場所にある場合は `SPARSECOMPLETION_PYTHON`・`SPARSECOMPLETION_CACHE`、データの場所は `--data-root` で指定できます。

移入元の全4条件の選定重み・テスト結果を用意します。新たに学ぶ構成は `main-only`、`bbox-only`、`height-only` です。

Open the repository root in PowerShell on a CUDA-capable machine. Prepare the `teacher-training` Conda environment and the [shared dataset](DATA_LAYOUT_JA.md). The launcher looks for the environment in this repository and then in the sibling `SparseCompletion_v1` directory. Use `SPARSECOMPLETION_PYTHON`, `SPARSECOMPLETION_CACHE`, and `--data-root` for custom locations.

Restore the selected weights and test records for all four imported conditions. The new variants are `main-only`, `bbox-only`, and `height-only`.

### 切り替えと事前確認 / Switch and verify

実行中の学習が終了してから切り替えてください。 `--verify` ではデータと必要な保存済み結果を照合します。

Wait for any running experiment to finish before switching branches. `--verify` checks the data and required saved results without training.

```powershell
git fetch origin
git switch 2026-12-01-auxiliary-task-ablation-v1
if ($LASTEXITCODE -eq 0) { .\START_AUX_ABLATION.cmd --verify --variant main-only --condition gt/raw }
```

### 学習開始 / Start training

事前確認が通ったら、次のうち実行したい範囲のコマンドを1行選びます。各試行は100エポック、seed 42・43・44で実行します。

After preflight passes, choose one command below. Each selected configuration runs for 100 epochs with seeds 42, 43, and 44.

```powershell
.\START_AUX_ABLATION.cmd --variant main-only --condition gt/raw # GT/raw の例 / GT/raw example
.\START_AUX_ABLATION.cmd --variant main-only bbox-only --condition gt/raw pseudo/raw # 複数条件 / Multiple conditions
.\START_AUX_ABLATION.cmd # 新規3構成×4条件×3 seed（最大36試行） / three new variants × four conditions × three seeds (up to 36 runs)
```

### 再開と保存先 / Resume and outputs

中断後は同じブランチで同じコマンドを再実行します。保存済みの状態から再開し、同じ設定で完了している条件は再利用します。保存先は `.local/auxiliary_task_ablation_v1/`。評価は 構成・条件フォルダの `test_results.csv` と、実験ルートの `comparison.csv` / `comparison.json` で確認できます。

Rerun the same command on the same branch to resume from its saved state. Completed runs with matching settings are reused. Outputs are under `.local/auxiliary_task_ablation_v1/`. See per-variant test CSVs and `comparison.csv` / `comparison.json` in the experiment root for the evaluation.

## 日本語の学習記録

### 目的

横断歩道の矩形とカメラ高さを補助タスクにして学習する価値を、bboxと高さの個別の寄与に分けて測る。

### どんな学習を行ったか

[移入元の再学習](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main)を対照として、bboxと高さの出力・損失の有無を比較した。全構成で単眼深度、信号状態、横断歩道の有無と4点を学習し、推定4点から2中点角度を計算した。

構成は `main-only`（両方なし）、`bbox-only`、`height-only`、`bbox-and-height`（両方あり、移入元の結果を使用）。モデルの共有部分、データ、初期化、最適化、深度ウォームアップ、検証スコアをそろえた。角度の追加損失、画像拡張、ImVisible追加は使用していない。

**実行済み**は新規3構成×4条件×3 seedの36試行。両方ありの12試行は移入元から再利用。

共通条件は `final`（訓練3,727枚・検証528枚・テスト1,074枚）、各100エポック、seed 42／43／44、FP32（TF32無効）、自前画像32枚／更新。各seedの重みは検証の角度MAE、2〜5 m深度RMSE、信号macro F1を使う共通スコアで選定した。

### 結果

同じ `final` テストにおけるseed 42・43・44の平均。―は対象の出力や指標がないことを示す。

| 条件 | 構成 | 2中点角度MAE (°) | 2–5 m RMSE (m) | 信号macro F1 | 4点誤差 (px) | 横断歩道の有無 F1 |
| --- | --- | --- | --- | --- | --- | --- |
| gt/raw | main-only | 13.534 | 0.745 | 0.9057 | 47.46 | 0.9076 |
| gt/raw | bbox-only | 13.506 | 0.724 | 0.9006 | 41.21 | 0.9172 |
| gt/raw | height-only | 14.878 | 0.744 | 0.9107 | 50.64 | 0.8980 |
| gt/raw | bbox-and-height | 13.719 | 0.723 | 0.9014 | 43.40 | 0.9210 |
| gt/canonical | main-only | 15.927 | 0.736 | 0.8840 | 45.47 | 0.9162 |
| gt/canonical | bbox-only | 14.114 | 0.711 | 0.8970 | 39.82 | 0.9170 |
| gt/canonical | height-only | 14.433 | 0.736 | 0.9049 | 45.79 | 0.9001 |
| gt/canonical | bbox-and-height | 14.673 | 0.726 | 0.9016 | 39.23 | 0.9176 |
| pseudo/raw | main-only | 9.386 | 1.401 | 0.9410 | 32.07 | 0.9376 |
| pseudo/raw | bbox-only | 8.310 | 1.410 | 0.9286 | 29.40 | 0.9396 |
| pseudo/raw | height-only | 9.596 | 1.412 | 0.9400 | 32.23 | 0.9345 |
| pseudo/raw | bbox-and-height | 8.836 | 1.395 | 0.9264 | 29.10 | 0.9424 |
| pseudo/canonical | main-only | 11.416 | 1.407 | 0.9350 | 30.45 | 0.9320 |
| pseudo/canonical | bbox-only | 10.642 | 1.383 | 0.9409 | 28.38 | 0.9460 |
| pseudo/canonical | height-only | 11.230 | 1.391 | 0.9369 | 30.97 | 0.9306 |
| pseudo/canonical | bbox-and-height | 11.434 | 1.389 | 0.9369 | 29.59 | 0.9301 |

| 条件 | 構成 | bbox IoU | 高さMAE (cm) |
| --- | --- | --- | --- |
| gt/raw | bbox-only | 0.4839 | — |
| gt/raw | height-only | — | 13.60 |
| gt/raw | bbox-and-height | 0.4893 | 14.08 |
| gt/canonical | bbox-only | 0.4770 | — |
| gt/canonical | height-only | — | 13.37 |
| gt/canonical | bbox-and-height | 0.5099 | 13.19 |
| pseudo/raw | bbox-only | 0.6291 | — |
| pseudo/raw | height-only | — | 13.03 |
| pseudo/raw | bbox-and-height | 0.6363 | 12.56 |
| pseudo/canonical | bbox-only | 0.6145 | — |
| pseudo/canonical | height-only | — | 12.69 |
| pseudo/canonical | bbox-and-height | 0.5945 | 13.15 |

### 考察

高さを外したままbboxを加えると、4点の座標誤差は4条件すべてで減少した。角度はGT/rawで13.534°→13.506°とほぼ同じで、GT/canonicalとpseudo/rawでは改善幅が大きかった。高さ単独の角度・信号への寄与は条件で変わった。bboxの効果は座標精度に一貫して現れ、角度への効果は深度教師・点順別に見る必要がある。

## Training summary in English

### Purpose

Isolate the contribution of bounding-box and camera-height supervision to the main tasks.

### Training

We used the [retrained import](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) as the control and toggled the bounding box and camera height heads and losses. Every variant learns depth, signal state, crosswalk presence, and four corners. The angle is computed from the two midpoints derived from the predicted corners.

The variants were `main-only`, `bbox-only`, `height-only`, and `bbox-and-height` (the imported control). Shared model initialization, data, optimization, depth warm-up, and checkpoint scoring were held constant. All variants used the original images from `final` and derived angles at evaluation.

**Completed** 36 new runs across three variants, four conditions, and three seeds, using the 12 imported runs as controls.

All runs use the `final` split (3,727 train, 528 validation, 1,074 test), 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, and 32 in-house images per update. Each seed uses the shared validation score for checkpoint selection, combining angle MAE, 2–5 m depth RMSE, and signal macro F1.

### Results

Mean over seeds 42, 43, and 44 on the same final test split. A dash marks an unavailable output or metric.

| Condition | Profile | Midpoint angle MAE (°) | 2–5 m RMSE (m) | Signal macro F1 | Corner error (px) | Presence F1 |
| --- | --- | --- | --- | --- | --- | --- |
| gt/raw | main-only | 13.534 | 0.745 | 0.9057 | 47.46 | 0.9076 |
| gt/raw | bbox-only | 13.506 | 0.724 | 0.9006 | 41.21 | 0.9172 |
| gt/raw | height-only | 14.878 | 0.744 | 0.9107 | 50.64 | 0.8980 |
| gt/raw | bbox-and-height | 13.719 | 0.723 | 0.9014 | 43.40 | 0.9210 |
| gt/canonical | main-only | 15.927 | 0.736 | 0.8840 | 45.47 | 0.9162 |
| gt/canonical | bbox-only | 14.114 | 0.711 | 0.8970 | 39.82 | 0.9170 |
| gt/canonical | height-only | 14.433 | 0.736 | 0.9049 | 45.79 | 0.9001 |
| gt/canonical | bbox-and-height | 14.673 | 0.726 | 0.9016 | 39.23 | 0.9176 |
| pseudo/raw | main-only | 9.386 | 1.401 | 0.9410 | 32.07 | 0.9376 |
| pseudo/raw | bbox-only | 8.310 | 1.410 | 0.9286 | 29.40 | 0.9396 |
| pseudo/raw | height-only | 9.596 | 1.412 | 0.9400 | 32.23 | 0.9345 |
| pseudo/raw | bbox-and-height | 8.836 | 1.395 | 0.9264 | 29.10 | 0.9424 |
| pseudo/canonical | main-only | 11.416 | 1.407 | 0.9350 | 30.45 | 0.9320 |
| pseudo/canonical | bbox-only | 10.642 | 1.383 | 0.9409 | 28.38 | 0.9460 |
| pseudo/canonical | height-only | 11.230 | 1.391 | 0.9369 | 30.97 | 0.9306 |
| pseudo/canonical | bbox-and-height | 11.434 | 1.389 | 0.9369 | 29.59 | 0.9301 |

| Condition | Profile | BBox IoU | Height MAE (cm) |
| --- | --- | --- | --- |
| gt/raw | bbox-only | 0.4839 | — |
| gt/raw | height-only | — | 13.60 |
| gt/raw | bbox-and-height | 0.4893 | 14.08 |
| gt/canonical | bbox-only | 0.4770 | — |
| gt/canonical | height-only | — | 13.37 |
| gt/canonical | bbox-and-height | 0.5099 | 13.19 |
| pseudo/raw | bbox-only | 0.6291 | — |
| pseudo/raw | height-only | — | 13.03 |
| pseudo/raw | bbox-and-height | 0.6363 | 12.56 |
| pseudo/canonical | bbox-only | 0.6145 | — |
| pseudo/canonical | height-only | — | 12.69 |
| pseudo/canonical | bbox-and-height | 0.5945 | 13.15 |

### Interpretation

Adding bbox with height disabled lowered corner error in all four conditions. Angle MAE barely changed in GT/raw (13.534° to 13.506°) and fell more in GT/canonical and pseudo/raw. The effect of height alone varied by condition. The bbox benefit was consistent for corner localization, while its impact on angle depended on depth supervision and corner order.

## 詳細設定と評価記録 / Detailed protocol and evaluation

- [`START_AUX_ABLATION.cmd`](START_AUX_ABLATION.cmd) · [手順と詳細設定 / Detailed protocol and commands](AUX_ABLATION_JA.md)
- [集計 / Summary](reports/final_runs/auxiliary_task_ablation_v1/comparison.csv)
- [全実験一覧 / Experiment index](https://github.com/ryosei0905/SparseCompletion_v2/tree/main)

<details>
<summary>旧データでの移入元記録 / Archived upstream experiments on the original split</summary>

## English

### 1. Goal
A lightweight multi-task network (`model.py`, `MultiTaskNet`) for pedestrian assistance from a phone camera (portrait, 512×256), targeting Android (ONNX → TFLite). From one image it predicts:

- **Metric depth** (UNet decoder, 0–20 m)
- **Zebra-crossing bbox + objectness** (up to 4 slots)
- **4 corner keypoints** per crossing
- **Traffic light state**: No-Light / Green / Red
- **Camera height**

### 2. Data (v3)
- 5,000 frames from the Roboflow COCO export (`Zebra Crossing Annotation Ver.2`), each with uint16-mm sensor depth (`depth&imu data baru november 3`). 3,600 crossing objects, 2,011 frames without a crossing. Camera heights are 120–160 cm.
- Image-to-depth sync verified by `frame_id`. **IMU is not used.**
- The split is **by recording session** (seed 42), so test sessions are never seen in training:

  | Split | Frames | Sessions |
  |---|---|---|
  | Train | 3,487 | 180 |
  | Val | 541 | 26 |
  | Test | 972 | 51 |

- Pseudo depth: Depth-Anything-V2-Large (relative), calibrated **per frame** to that frame's GT with a degree-2 polynomial. Mean calibration MAE is 1.28 m.

### 3. Experiment design (2×2 grid)

| | Keypoints `raw` (annotation order) | Keypoints `canonical` (TL, TR, BL, BR) |
|---|---|---|
| **Depth `gt`**: loss on sensor depth, valid pixels only | `gt_raw` | `gt_canonical` |
| **Depth `pseudo`**: loss on Depth-Anything pseudo labels, all pixels | `pseudo_raw` | `pseudo_canonical` |

- **Canonical corner order** (`kpt_order.py`):
  1. Sort the 4 points clockwise around their centroid.
  2. The top edge is the adjacent pair with the smallest mean y; its left end is TL.
  3. Output order is [TL, TR, BL, BR].

  Raw annotations follow a consistent TL/TR/BL/BR order in only ~70% of objects. The common bbox-center quadrant rule fails on 79.9% of objects. The edge-based rule never produces a twisted quad, but ~42% of objects are inherently ambiguous: nearly flat top edge, near-duplicate corners, or corners on the image border.
- Common settings: `efficientnet_b0`, SoftDelta depth loss, L1 + CIoU bbox loss, 50 epochs, batch 32, AdamW + OneCycle (lr 3e-4), single seed 42.
- Evaluation is on the test split. Depth is **always** compared to GT sensor depth (valid pixels, 0.5–20 m).

### 4. Results (test split)

**Depth vs GT sensor**

| Model | δ1 ↑ | AbsRel ↓ | RMSE (m) ↓ | 0–5 m δ1 ↑ | Holes predicted < 2 m ↓ |
|---|---|---|---|---|---|
| gt_raw | **0.770** | 0.215 | 2.79 | **0.846** | 33.5% |
| gt_canonical | **0.770** | 0.211 | 2.78 | 0.843 | 33.8% |
| pseudo_raw | 0.704 | 0.260 | 2.26 | 0.711 | **0.0%** |
| pseudo_canonical | 0.706 | 0.264 | 2.27 | 0.706 | **0.0%** |
| *Teacher (pseudo label itself)* | 0.766 | 0.202 | 2.02 | 0.764 | – |

**Detection, keypoints, traffic light**

| Model | bbox IoU ↑ | kpt err (px) ↓ | PCK@10px ↑ | Light acc | Light bal-acc ↑ | Light macro-F1 ↑ |
|---|---|---|---|---|---|---|
| gt_raw | 0.483 | 41.8 | 0.187 | 0.958 | 0.771 | 0.832 |
| gt_canonical | 0.485 | 40.8 | 0.207 | 0.962 | 0.766 | 0.839 |
| pseudo_raw | 0.564 | 39.3 | 0.263 | **0.968** | **0.818** | **0.880** |
| pseudo_canonical | **0.596** | **35.2** | **0.320** | 0.964 | 0.794 | 0.862 |

Keypoint error is measured after canonicalizing both prediction and GT, so raw and canonical runs are compared fairly. Light test support: No-Light 868, Green 39, Red 65.

Full tables (per zone, per corner, per-class P/R/F1, confusion matrices) are in [`results_v3_en.md`](results_v3_en.md).

### 5. Key findings
1. **Pseudo-trained students copy the teacher, including its errors.** Even with oracle per-frame calibration, the teacher reaches only δ1 0.766. Pseudo students stay below it (~0.705), and their error maps reproduce the teacher's error regions. For example, on the white-car frame the teacher scores δ1 0.62, the pseudo students 0.59–0.67, and the GT students 0.91.
2. **The teacher is weakest at close range (0–5 m).** This is the most important range for pedestrians: GT models reach δ1 0.85 there, pseudo models ~0.71.
3. **GT-trained models fail in sensor holes.** On pixels where the sensor gives no depth (sky, far objects, glossy surfaces), they predict < 2 m on ~34% of pixels. Pseudo models predict 0% there. The two supervision sources have **complementary** weaknesses.
4. **Pseudo depth helps the other heads.** bbox IoU rises from 0.48 to 0.56–0.60, and light balanced accuracy from 0.77 to 0.79–0.82. A plausible reason is denser, smoother depth supervision giving better shared features.
5. **Canonical corner order helps when paired with pseudo depth.** Keypoint error drops from 39.3 to 35.2 px and PCK@10 rises from 0.26 to 0.32, with no keypoint collapse (spread ≈ 1.0). With GT depth the gain is small.
6. **Traffic light:** errors are mostly missed lights predicted as No-Light, not Green↔Red swaps. Red recall (60–66%) is the weakest. Data is limited, and with 39 Green test frames one frame equals 2.6 points.
7. **Detection** works well on near crossings. It misses far or small crossings at the image border and sometimes merges two adjacent crossings into one box.

### 6. Figures

| Depth predictions | Error maps (AbsRel vs GT) |
|---|---|
| ![depth](fig_v3_en_depth.png) | ![error](fig_v3_en_error.png) |

| Detection (GT white dashed, prediction colored) | Traffic light F1 + confusion matrices |
|---|---|
| ![detection](fig_v3_en_detection.png) | ![light](fig_v3_en_light.png) |

### 7. Next steps
- **GT + pseudo (fill-only)**: GT depth on valid pixels, with the teacher filling only the sensor holes (`teacher_fill_only=True` in `train.py`). This targets findings 1–3 together.
- A permutation-invariant ("matched") keypoint loss for ambiguous corners.
- Traffic-light head: class weighting or label smoothing, no hue jitter, and a higher-resolution light branch.
- Multiple seeds to measure variance.

### 8. Reproduce
Environment: conda env `shimo_ml` (Python 3.10, torch 2.5.1, timm 1.0.19, transformers 4.56.1).
```bash
python prepare_v3.py        # extract zips -> ds_v3/, build dataset_v3.csv (session split)
python make_teacher_v3.py   # Depth-Anything-V2-Large pseudo labels + per-frame calibration
python train_v3.py          # train the 2x2 grid, test eval -> eval_results_v3.csv
python evaluate_v3.py       # re-evaluate all checkpoints/v3_*_last.pt
python report_v3_en.py      # English report + figures -> results_v3_en.md, fig_v3_en_*.png
```
The datasets (`ds_v3/`, zip files) and checkpoints are not stored in this repository.

---

## 日本語

### 1. 目的
スマートフォンカメラ画像（縦向き 512×256）から歩行者支援を行う、軽量なマルチタスクネットワーク（`model.py` の `MultiTaskNet`）です。Android への展開（ONNX → TFLite）を想定しています。1枚の画像から以下を推定します。

- **メトリック深度**（UNet デコーダ、0–20 m）
- **横断歩道のバウンディングボックスと objectness**（最大4スロット）
- 横断歩道ごとの **4隅のキーポイント**
- **信号状態**：No-Light / Green / Red
- **カメラ高さ**

### 2. データ（v3）
- Roboflow の COCO エクスポート（`Zebra Crossing Annotation Ver.2`）の 5,000 フレームです。各フレームに uint16（mm）のセンサ深度（`depth&imu data baru november 3`）が付いています。横断歩道オブジェクトは 3,600 個で、横断歩道のないフレームが 2,011 枚あります。カメラ高さは 120–160 cm です。
- 画像と深度の同期は `frame_id` で確認済みです。**IMU は使用していません。**
- 分割は **記録セッション単位**（seed 42）で、テストのセッションは学習に一切含まれません。

  | 分割 | フレーム数 | セッション数 |
  |---|---|---|
  | Train | 3,487 | 180 |
  | Val | 541 | 26 |
  | Test | 972 | 51 |

- 擬似深度：Depth-Anything-V2-Large（相対深度）の出力を、**フレームごとに**そのフレームの GT に2次多項式でキャリブレーションしたものです。キャリブレーションの平均 MAE は 1.28 m です。

### 3. 実験設計（2×2 グリッド）

| | キーポイント `raw`（アノテーション順） | キーポイント `canonical`（TL, TR, BL, BR） |
|---|---|---|
| **深度 `gt`**：センサ深度で学習（有効画素のみ） | `gt_raw` | `gt_canonical` |
| **深度 `pseudo`**：Depth-Anything 擬似ラベルで学習（全画素） | `pseudo_raw` | `pseudo_canonical` |

- **正規化した角の順序**（`kpt_order.py`）：
  1. 4点を重心まわりに時計回りに並べます。
  2. 平均 y が最小の隣接ペアを上辺とし、その左端を TL とします。
  3. 出力順は [TL, TR, BL, BR] です。

  元のアノテーションで TL/TR/BL/BR の順が一貫しているのは約70%だけです。よく使われる「bbox 中心による象限判定」は 79.9% のオブジェクトで失敗します。辺ベースの方法ではねじれた四角形は生じませんが、約42%のオブジェクトは本質的に曖昧です（上辺がほぼ水平、角がほぼ重複、または角が画像端にある）。
- 共通設定：`efficientnet_b0`、SoftDelta 深度損失、L1 + CIoU の bbox 損失、50 エポック、バッチ 32、AdamW + OneCycle（lr 3e-4）、seed 42 の1回のみ。
- 評価はテスト分割で行います。深度は**常に** GT センサ深度と比較します（有効画素、0.5–20 m）。

### 4. 結果（テスト分割）

**深度（GT センサとの比較）**

| モデル | δ1 ↑ | AbsRel ↓ | RMSE (m) ↓ | 0–5 m δ1 ↑ | 欠損部で 2 m 未満と予測 ↓ |
|---|---|---|---|---|---|
| gt_raw | **0.770** | 0.215 | 2.79 | **0.846** | 33.5% |
| gt_canonical | **0.770** | 0.211 | 2.78 | 0.843 | 33.8% |
| pseudo_raw | 0.704 | 0.260 | 2.26 | 0.711 | **0.0%** |
| pseudo_canonical | 0.706 | 0.264 | 2.27 | 0.706 | **0.0%** |
| *教師（擬似ラベルそのもの）* | 0.766 | 0.202 | 2.02 | 0.764 | – |

**検出・キーポイント・信号**

| モデル | bbox IoU ↑ | キーポイント誤差 (px) ↓ | PCK@10px ↑ | 信号 正解率 | 信号 バランス正解率 ↑ | 信号 macro-F1 ↑ |
|---|---|---|---|---|---|---|
| gt_raw | 0.483 | 41.8 | 0.187 | 0.958 | 0.771 | 0.832 |
| gt_canonical | 0.485 | 40.8 | 0.207 | 0.962 | 0.766 | 0.839 |
| pseudo_raw | 0.564 | 39.3 | 0.263 | **0.968** | **0.818** | **0.880** |
| pseudo_canonical | **0.596** | **35.2** | **0.320** | 0.964 | 0.794 | 0.862 |

キーポイント誤差は、予測と GT の両方を正規化順に並べ替えてから測っています。そのため raw と canonical を公平に比較できます。信号のテスト件数は No-Light 868、Green 39、Red 65 です。

全ての表（距離帯別、角ごと、クラス別 P/R/F1、混同行列）は [`results_v3_en.md`](results_v3_en.md) にあります。

### 5. 主な知見
1. **擬似ラベルで学習したモデルは、誤りも含めて教師をそのまま模倣します。** フレームごとの理想的なキャリブレーションを使っても、教師の δ1 は 0.766 にとどまります。擬似ラベルで学習したモデルはそれを下回り（約 0.705）、誤差マップも教師と同じ領域で誤っています。たとえば白い車のフレームでは、教師が δ1 0.62、pseudo モデルが 0.59–0.67、GT モデルが 0.91 です。
2. **教師は近距離（0–5 m）が最も弱いです。** 歩行者にとって最も重要な範囲で、GT モデルは δ1 0.85、pseudo モデルは約 0.71 です。
3. **GT で学習したモデルはセンサの欠損部で破綻します。** センサが深度を返さない画素（空、遠方物体、光沢面）の約34%で 2 m 未満と予測します。pseudo モデルではこれが 0% です。2つの教師信号は**相補的な**弱点を持っています。
4. **擬似深度は他のヘッドの性能を向上させます。** bbox IoU は 0.48 から 0.56–0.60 に、信号のバランス正解率は 0.77 から 0.79–0.82 に上がります。密で滑らかな深度教師信号によって、共有特徴が良くなったためと考えられます。
5. **正規化した角の順序は、擬似深度と組み合わせたときに有効です。** キーポイント誤差は 39.3 から 35.2 px に下がり、PCK@10 は 0.26 から 0.32 に上がります。キーポイントの崩壊もありません（spread ≈ 1.0）。GT 深度との組み合わせでは改善は小さいです。
6. **信号：** 誤りの多くは信号の見逃し（No-Light と予測）で、Green と Red の取り違えではありません。Red の再現率（60–66%）が最も低いです。データ量が少なく、テストの Green は 39 枚しかないため、1枚で 2.6 ポイント変わります。
7. **検出**は近くの横断歩道ではうまく機能します。画像端にある遠方や小さな横断歩道は見逃しやすく、隣接する2つの横断歩道を1つの箱にまとめてしまうこともあります。

### 6. 図

| 深度予測 | 誤差マップ（GT に対する AbsRel） |
|---|---|
| ![depth](fig_v3_en_depth.png) | ![error](fig_v3_en_error.png) |

| 検出（GT：白破線、予測：色付き） | 信号の F1 と混同行列 |
|---|---|
| ![detection](fig_v3_en_detection.png) | ![light](fig_v3_en_light.png) |

### 7. 今後の課題
- **GT + 擬似ラベル（欠損補完のみ）**：有効画素では GT 深度を使い、教師はセンサ欠損部だけを補完します（`train.py` の `teacher_fill_only=True`）。知見 1–3 にまとめて対処できます。
- 曖昧な角に対応する、並べ替え不変（matched）のキーポイント損失。
- 信号ヘッドの改善：クラス重み付けや label smoothing、色相ジッタの除去、高解像度の信号ブランチ。
- 複数シードによる分散の評価。

### 8. 再現手順
環境：conda env `shimo_ml`（Python 3.10、torch 2.5.1、timm 1.0.19、transformers 4.56.1）。
```bash
python prepare_v3.py        # zip を ds_v3/ に展開し、dataset_v3.csv を作成（セッション単位で分割）
python make_teacher_v3.py   # Depth-Anything-V2-Large 擬似ラベル + フレームごとのキャリブレーション
python train_v3.py          # 2x2 グリッドを学習し、テスト評価 -> eval_results_v3.csv
python evaluate_v3.py       # checkpoints/v3_*_last.pt を全て再評価
python report_v3_en.py      # 英語レポートと図 -> results_v3_en.md, fig_v3_en_*.png
```
データセット（`ds_v3/` と zip ファイル）とチェックポイントはこのリポジトリには含めていません。

</details>

## TFLite変換 / TFLite export

FP32・FP16の変換手順は [TFLite変換](TFLITE_EXPORT.md) を参照してください。
See [TFLite export](TFLITE_EXPORT.md) for FP32 and FP16 conversion.
