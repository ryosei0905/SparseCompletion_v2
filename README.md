# 2中点・直接角度を出力する学習 / Native midpoint and direct-angle outputs

**旧実験アーカイブ / Historical experiment archive**

bbox・カメラ高さありで実施した旧実験のコード、学習条件、結果を保存しています。現行のbbox・高さなしの実験は [v1ブランチ](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1) にあります。

This branch preserves the old code, protocol, and results with bounding-box and camera-height supervision. The current comparison lives on the [v1 branch](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1).

[旧評価結果・選定記録・学習曲線 / Historical test results, checkpoint selection, and validation history](reports/final_runs/angle_native_geometry_v1/)

[日本語](#日本語の学習記録) | [English](#training-summary-in-english)

## 学習手順 / How to train

### 準備 / Prerequisites

PowerShellでこのリポジトリのルートを開きます。CUDAが使えるPCで、Condaの `teacher-training` 環境と [共有データ](DATA_LAYOUT_JA.md) を用意します。起動ファイルはこのリポジトリ内の環境、次に隣の `SparseCompletion_v1` 内の環境を探します。別の場所にある場合は `SPARSECOMPLETION_PYTHON`・`SPARSECOMPLETION_CACHE`、データの場所は `--data-root` で指定できます。

このアーカイブで旧設定を再現するときは、bbox・高さありの移入元の対照を使います。 対応条件はGT/rawとpseudo/rawです。 `--profile` は `midpoint`、`angle`、`midpoint-angle`、または `all`。単独の角度プロファイルだけなら `--profile angle` を追加します。 現行のbbox・高さなしの実験にはREADME冒頭のv1リンクを使ってください。

Open the repository root in PowerShell on a CUDA-capable machine. Prepare the `teacher-training` Conda environment and the [shared dataset](DATA_LAYOUT_JA.md). The launcher looks for the environment in this repository and then in the sibling `SparseCompletion_v1` directory. Use `SPARSECOMPLETION_PYTHON`, `SPARSECOMPLETION_CACHE`, and `--data-root` for custom locations.

Reproducing this archive requires the imported bbox-and-height controls. Supported conditions are GT/raw and pseudo/raw. Profile choices are `midpoint`, `angle`, `midpoint-angle`, or `all`. Add `--profile angle` to select just the angle profile. Use the v1 link at the top of this README for the current bbox-free, height-free setup.

### 切り替えと事前確認 / Switch and verify

実行中の学習が終了してから切り替えてください。 `--verify` ではデータと必要な保存済み結果を照合します。

Wait for any running experiment to finish before switching branches. `--verify` checks the data and required saved results without training.

```powershell
git fetch origin
git switch 2026-12-06-angle-native-geometry-v2-bbox-height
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

中断後は同じブランチで同じコマンドを再実行します。保存済みの状態から再開し、同じ設定で完了している条件は再利用します。保存先は `.local/angle_native_geometry_v1/`。評価は 条件フォルダの `comparison.csv` / `comparison.json` と、プロファイル別の `test_results.csv` で確認できます。

Rerun the same command on the same branch to resume from its saved state. Completed runs with matching settings are reused. Outputs are under `.local/angle_native_geometry_v1/`. See per-condition `comparison.csv` / `comparison.json` and per-profile `test_results.csv` for the evaluation.

## 日本語の学習記録

### 目的

4点を介さず2中点や角度を直接推定すると、角度MAEを下げられるかを調べ、座標から計算した角度と直接出力した角度を比較する。

### どんな学習を行ったか

[4点を維持した角度実験](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1)を対照に、4点出力と座標損失を外して幾何出力を置き換えた。EfficientNet-B0と、単眼深度、信号、横断歩道の有無、bbox、カメラ高さは維持した。教師の手前・奥の中点と角度は従来の4点アノテーションから計算する。

`midpoint` は2中点だけを回帰する（L1、重み1.0）。`angle` は画像実画素スケールの180°周期の角度を倍角ベクトルで出す（重み0.1）。`midpoint-angle` は両方を別々に出力する。重み選定には2中点から求めた角度を使い、`angle` だけは直接角度を使う。両方を出す構成ではテストで両方のMAEを記録した。

**実行済み**は3構成×GT/raw・pseudo/raw×3 seedの18試行。中点は元の手前・奥の定義に固定している。

共通条件は `final`（訓練3,727枚・検証528枚・テスト1,074枚）、各100エポック、seed 42／43／44、FP32（TF32無効）、自前画像32枚／更新。各seedの重みは検証の角度MAE、2〜5 m深度RMSE、信号macro F1を使う共通スコアで選定した。

### 結果

同じ `final` テストにおけるseed 42・43・44の平均。―は対象の出力や指標がないことを示す。

| 条件 | 構成 | 2中点角度MAE (°) | 直接角度MAE (°) | 2–5 m RMSE (m) | 信号macro F1 | 2中点の位置誤差 (px) | 横断歩道の有無 F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gt/raw | four-point-only | 13.719 | — | 0.723 | 0.9014 | 35.56 | 0.9210 |
| gt/raw | four-point-plus-angle | 11.612 | — | 0.738 | 0.9055 | 33.57 | 0.9207 |
| gt/raw | midpoint | 15.948 | — | 0.726 | 0.9031 | 39.69 | 0.9194 |
| gt/raw | angle | — | 13.021 | 0.740 | 0.9032 | — | 0.9098 |
| gt/raw | midpoint-angle | 14.904 | 11.435 | 0.748 | 0.8810 | 40.74 | 0.9165 |
| pseudo/raw | four-point-only | 8.836 | — | 1.395 | 0.9264 | 23.81 | 0.9424 |
| pseudo/raw | four-point-plus-angle | 8.117 | — | 1.398 | 0.9431 | 23.46 | 0.9408 |
| pseudo/raw | midpoint | 12.140 | — | 1.381 | 0.9281 | 30.84 | 0.9320 |
| pseudo/raw | angle | — | 9.489 | 1.388 | 0.9263 | — | 0.9375 |
| pseudo/raw | midpoint-angle | 10.424 | 8.346 | 1.414 | 0.9300 | 29.00 | 0.9358 |

各セルは角度のMAE／P90（°）。長さ帯の対象数は順に68・141・577物体。P90は各seedの90パーセンタイルを平均した。

| 条件 | 構成 | 角度の算出方法 | <32 px MAE / P90 | 32–<64 px MAE / P90 | ≥64 px MAE / P90 |
| --- | --- | --- | --- | --- | --- |
| gt/raw | four-point-only | 2中点由来 | 33.44 / 72.99 | 16.07 / 37.30 | 10.82 / 25.87 |
| gt/raw | four-point-plus-angle | 2中点由来 | 26.74 / 66.16 | 13.96 / 31.32 | 9.26 / 20.32 |
| gt/raw | midpoint | 2中点由来 | 30.96 / 70.66 | 19.05 / 52.61 | 13.42 / 36.14 |
| gt/raw | angle | 直接推定 | 24.84 / 61.94 | 15.90 / 41.52 | 10.92 / 25.90 |
| gt/raw | midpoint-angle | 2中点由来 | 31.17 / 71.98 | 17.26 / 45.88 | 12.41 / 30.61 |
| gt/raw | midpoint-angle | 直接推定 | 23.65 / 57.05 | 13.80 / 32.51 | 9.42 / 20.62 |
| pseudo/raw | four-point-only | 2中点由来 | 26.27 / 65.34 | 11.59 / 29.16 | 6.11 / 12.25 |
| pseudo/raw | four-point-plus-angle | 2中点由来 | 26.03 / 67.24 | 9.94 / 24.08 | 5.56 / 11.37 |
| pseudo/raw | midpoint | 2中点由来 | 29.87 / 65.01 | 15.38 / 42.84 | 9.26 / 21.71 |
| pseudo/raw | angle | 直接推定 | 22.58 / 60.03 | 11.78 / 27.36 | 7.39 / 16.20 |
| pseudo/raw | midpoint-angle | 2中点由来 | 27.52 / 64.38 | 11.29 / 28.22 | 8.20 / 17.07 |
| pseudo/raw | midpoint-angle | 直接推定 | 22.44 / 56.07 | 9.94 / 23.18 | 6.29 / 13.41 |

### 考察

中点のみは両条件で4点＋角度損失の対照より角度MAEが大きかった。GT/rawの両出力構成では直接角度が対照より約0.18°小さい一方、同じモデルの中点由来角度と信号macro F1は悪化した。pseudo/rawでは直接角度も対照に届かなかった。座標から線を引く用途では中点由来の成績を重視し、直接角度だけを比較する場合は出力と重み選定に使った指標を明記する。

## Training summary in English

### Purpose

Test whether predicting midpoints or orientation directly improves angle MAE, and compare the coordinate-derived and direct outputs.

### Training

This study replaced four-corner outputs and their coordinate loss with new geometry heads, using the [four-corner angle experiment](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1) as a control. It retains EfficientNet-B0 and the depth, signal state, crosswalk presence, bbox, and camera height outputs. Targets for near/far midpoints and angle are derived from the same corner annotations.

`midpoint` predicts two midpoints (L1, weight 1.0). `angle` predicts a doubled-angle vector in pixel aspect ratio for a 180°-periodic orientation (weight 0.1). `midpoint-angle` predicts both with independent heads. Checkpoint selection uses midpoint-derived angle, except for the angle-only profile, which uses direct angle. Both MAEs are reported for the combined profile.

**Completed** 18 runs across three profiles, GT/raw and pseudo/raw, and three seeds. Midpoints retain their original near/far identities.

All runs use the `final` split (3,727 train, 528 validation, 1,074 test), 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, and 32 in-house images per update. Each seed uses the shared validation score for checkpoint selection, combining angle MAE, 2–5 m depth RMSE, and signal macro F1.

### Results

Mean over seeds 42, 43, and 44 on the same final test split. A dash marks an unavailable output or metric.

| Condition | Profile | Midpoint angle MAE (°) | Direct angle MAE (°) | 2–5 m RMSE (m) | Signal macro F1 | Midpoint position error (px) | Presence F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| gt/raw | four-point-only | 13.719 | — | 0.723 | 0.9014 | 35.56 | 0.9210 |
| gt/raw | four-point-plus-angle | 11.612 | — | 0.738 | 0.9055 | 33.57 | 0.9207 |
| gt/raw | midpoint | 15.948 | — | 0.726 | 0.9031 | 39.69 | 0.9194 |
| gt/raw | angle | — | 13.021 | 0.740 | 0.9032 | — | 0.9098 |
| gt/raw | midpoint-angle | 14.904 | 11.435 | 0.748 | 0.8810 | 40.74 | 0.9165 |
| pseudo/raw | four-point-only | 8.836 | — | 1.395 | 0.9264 | 23.81 | 0.9424 |
| pseudo/raw | four-point-plus-angle | 8.117 | — | 1.398 | 0.9431 | 23.46 | 0.9408 |
| pseudo/raw | midpoint | 12.140 | — | 1.381 | 0.9281 | 30.84 | 0.9320 |
| pseudo/raw | angle | — | 9.489 | 1.388 | 0.9263 | — | 0.9375 |
| pseudo/raw | midpoint-angle | 10.424 | 8.346 | 1.414 | 0.9300 | 29.00 | 0.9358 |

Cells report angle MAE / P90 in degrees. The bands contain 68, 141, and 577 objects. P90 is averaged across seed-specific 90th percentiles.

| Condition | Profile | Angle output | <32 px MAE / P90 | 32–<64 px MAE / P90 | ≥64 px MAE / P90 |
| --- | --- | --- | --- | --- | --- |
| gt/raw | four-point-only | Midpoint-derived | 33.44 / 72.99 | 16.07 / 37.30 | 10.82 / 25.87 |
| gt/raw | four-point-plus-angle | Midpoint-derived | 26.74 / 66.16 | 13.96 / 31.32 | 9.26 / 20.32 |
| gt/raw | midpoint | Midpoint-derived | 30.96 / 70.66 | 19.05 / 52.61 | 13.42 / 36.14 |
| gt/raw | angle | Direct | 24.84 / 61.94 | 15.90 / 41.52 | 10.92 / 25.90 |
| gt/raw | midpoint-angle | Midpoint-derived | 31.17 / 71.98 | 17.26 / 45.88 | 12.41 / 30.61 |
| gt/raw | midpoint-angle | Direct | 23.65 / 57.05 | 13.80 / 32.51 | 9.42 / 20.62 |
| pseudo/raw | four-point-only | Midpoint-derived | 26.27 / 65.34 | 11.59 / 29.16 | 6.11 / 12.25 |
| pseudo/raw | four-point-plus-angle | Midpoint-derived | 26.03 / 67.24 | 9.94 / 24.08 | 5.56 / 11.37 |
| pseudo/raw | midpoint | Midpoint-derived | 29.87 / 65.01 | 15.38 / 42.84 | 9.26 / 21.71 |
| pseudo/raw | angle | Direct | 22.58 / 60.03 | 11.78 / 27.36 | 7.39 / 16.20 |
| pseudo/raw | midpoint-angle | Midpoint-derived | 27.52 / 64.38 | 11.29 / 28.22 | 8.20 / 17.07 |
| pseudo/raw | midpoint-angle | Direct | 22.44 / 56.07 | 9.94 / 23.18 | 6.29 / 13.41 |

### Interpretation

Midpoint-only produced higher orientation MAE than the four-corner-plus-angle control in both conditions. In the GT/raw combined model, direct angle was about 0.18° better than that control, while the midpoint-derived angle and signal macro F1 worsened. The pseudo/raw direct angle did not beat the control. A use case that draws the centerline depends on the coordinate-derived result. Direct-angle comparisons should identify both the reported output and the checkpoint-selection metric.

## 詳細設定と評価記録 / Detailed protocol and evaluation

- [`START_ANGLE_NATIVE.cmd`](START_ANGLE_NATIVE.cmd) · [手順と詳細設定 / Detailed protocol and commands](ANGLE_NATIVE_JA.md)
- [集計 / Summary](reports/final_runs/angle_native_geometry_v1/gt_raw/comparison.csv) · [比較 1 / Comparison 1](reports/final_runs/angle_native_geometry_v1/pseudo_raw/comparison.csv)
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
