# SparseCompletion_v2

[日本語](#日本語の学習記録) | [English](#training-summary-in-english)

## 推奨TFLiteモデル / Recommended TFLite model

**[4段軽量FP16ファイル・seed 44](https://github.com/ryosei0905/SparseCompletion_v2/blob/2026-12-15-integrated-tflite-models-v1/models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp16.tflite)** · [配布一覧](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1) · [学習設定と評価](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1)

ファイル名は `efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp16.tflite`。学習は `2026-12-15-integrated-mobile-comparison-v1` の `decoder` 構成（GT/raw、seed 44、epoch 87）、配布ファイルは `2026-12-15-integrated-tflite-models-v1` の `models/recommended/` にあります。3 seedではseed 44の検証総合スコアが最大でした。既報の7.58 MiB・9.13 msは構成の3 seed平均です。

The download is the EfficientNet-B0 four-stage lightweight decoder with FP16 weights. It uses the GT/raw seed-44, epoch-87 checkpoint selected by validation. See the distribution branch for all seeds and the training branch for the recipe and measurements.

2026-12-24の再変換・再評価では、自前テスト1,074枚のセンサ深度2～5 mに対応する有効画素で、FP16とPyTorchの深度差が5 cmを超えた割合は0.109%でした。局所的な差は残るため、端末上での精度と遅延は実測が必要です。[全件の再評価と画素別照合](reports/tflite_rerun_20261224/README.md)。

In the 2026-12-24 re-evaluation, 0.109% of valid sensor-depth pixels at 2–5 m differed by more than 5 cm between the FP16 candidate and PyTorch across 1,074 test images. Local differences remain; accuracy and latency on the phone still require measurement. [Full re-evaluation and spatial check](reports/tflite_rerun_20261224/README.md).

## 学習手順 / How to train

PowerShellでリポジトリを開き、下表から実験ブランチに切り替えます。各READMEにCUDA環境、共有データ、必要な対照重み、事前確認、起動、再開方法を記載しています。新しい環境では、移入元ブランチのGT/rawから始め、後続の比較に必要な保存済み対照を準備します。

Open the repository in PowerShell and switch to the experiment branch below. Each README lists the CUDA environment, shared data, required controls, preflight, launch, and resume steps. On a fresh workspace, start with imported GT/raw and prepare the saved controls required by later experiments.

```powershell
git fetch origin
git switch 2026-12-01-import-godofinvoker44-main
if ($LASTEXITCODE -eq 0) { .\START_FINAL_BASELINE.cmd --verify --condition gt/raw }
```

| 実験 / Experiment | 起動ファイル / Launcher |
| --- | --- |
| [移入元の基準学習 / Imported baseline](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main#学習手順--how-to-train) | `START_FINAL_BASELINE.cmd` |
| [bbox・高さの補助タスク比較 / Auxiliary-task ablation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1#学習手順--how-to-train) | `START_AUX_ABLATION.cmd` |
| [学習時のデータ拡張 / Training augmentation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1#学習手順--how-to-train) | `START_AUGMENTATION.cmd` |
| [RGBとHSVの比較 / RGB versus HSV input](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-input-color-space-hsv-v1#学習手順) | `START_INPUT_HSV.cmd` |
| [深度デコーダーへの彩度・明度の追加 / Saturation and value for depth](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-hsv-fusion-v1#学習手順) | `START_DEPTH_HSV_FUSION.cmd` |
| [元画像と左右反転の併用 / Paired horizontal-flip augmentation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-augmentation-v2#実行--usage) | `START_AUGMENTATION.cmd` |
| [ImVisible信号識別 v1 / ImVisible signal V1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1#学習手順--how-to-train) | `START_SIGNAL_IMVISIBLE.cmd` |
| [ImVisible信号識別 v2 / ImVisible signal V2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2#学習手順--how-to-train) | `START_SIGNAL_IMVISIBLE.cmd` |
| [4点＋補助損失 / Four points with auxiliary losses](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1#学習手順--how-to-train) | `START_ANGLE_FOUR_POINT.cmd` |
| [2中点・直接角度 / Native midpoints and angle](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1#学習手順--how-to-train) | `START_ANGLE_NATIVE.cmd` |
| [旧4点＋補助損失 / Historical four-point study](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v2-bbox-height#学習手順--how-to-train) | `START_ANGLE_FOUR_POINT.cmd` |
| [旧2中点・直接角度 / Historical native geometry](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height#学習手順--how-to-train) | `START_ANGLE_NATIVE.cmd` |
| [格子ヘッド / Spatial-grid head](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-spatial-grid-v1#学習手順--how-to-train) | `START_ANGLE_SPATIAL_GRID.cmd` |
| [距離帯別RMSE / Zoned depth RMSE](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-zoned-rmse-v1#学習手順) | `START_DEPTH_ZONED_RMSE.cmd` |
| [PCGradと勾配診断 / PCGrad and gradient diagnostics](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-pcgrad-main-only-v1#実行方法) | `START_PCGRAD.cmd` |
| [4点と直接角度 V2 / Four points and direct angle V2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v2#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_ANGLE_FOUR_POINT.cmd` |
| [2中点と独立角度 V2 / Native midpoint and angle V2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v2#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_ANGLE_NATIVE.cmd` |
| [格子4点と直接角度 V2 / Spatial four-point and direct angle V2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-spatial-grid-v2#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_ANGLE_SPATIAL_GRID.cmd` |
| [近距離深度の重み付け / Near-range depth weighting](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-08-depth-near-range-v1#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_DEPTH_NEAR_RANGE.cmd` |
| [入口の局所深度損失 / Local entrance-depth loss](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-entrance-loss-v1#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_DEPTH_ENTRANCE.cmd` |
| [入口距離の直接回帰 / Direct entrance-distance regression](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-depth-entrance-distance-regression-v1#学習手順--usage) | `START_ENTRANCE_REGRESSION.cmd` |
| [入口距離を直接回帰する統合モデル / Integrated entrance-distance regression](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-integrated-depth-entrance-regression-v1#学習手順--usage) | `START_INTEGRATED_ENTRANCE.cmd` |
| [軽量深度デコーダーの3段化 / Three-stage lightweight depth decoder](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-decoder-three-stage-v1#実行方法--usage) | `START_DEPTH_DECODER_STAGES.cmd` |
| [学習時の深度マップ補助 / Dense supervision for entrance regression](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-entrance-dense-supervision-v1#実行方法--usage) | `START_DEPTH_DENSE_SUPERVISION.cmd` |
| [深度デコーダーの拡張畳み込み / Dilated depth decoder](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-dilated-decoder-v1#実行方法) | `START_DEPTH_DILATED_DECODER.cmd` |
| [深度デコーダー後半の拡張畳み込み / Later-stage dilated depth decoder](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-dilated-decoder-v2#実行方法) | `START_DEPTH_DILATED_DECODER.cmd` |
| [深度デコーダーのチャネル幅 / Depth-decoder channel width](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-decoder-width-v1#実行方法) | `START_DEPTH_DECODER_WIDTH.cmd` |
| [軽量深度デコーダーの後半幅 / Selective width of the lightweight depth decoder](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-selective-width-v1#結果) | `START_DEPTH_LIGHTWEIGHT_SELECTIVE_WIDTH.cmd` |
| [前半2段だけの軽量深度デコーダー / Coarse-stage lightweight depth decoder](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-hybrid-v1#実行方法) | `START_DEPTH_LIGHTWEIGHT_HYBRID.cmd` |
| [最終深度アップ段の一層を軽量化 / Separable final depth convolution](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-final-conv-v1#実行方法) | `START_DEPTH_LIGHTWEIGHT_FINAL_CONV.cmd` |
| [軽量深度デコーダー / Lightweight depth decoder](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-lightweight-v1#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_DEPTH_LIGHTWEIGHT.cmd` |
| [モバイル向けエンコーダー / Mobile encoders](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-encoder-comparison-v1#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_ENCODER_COMPARISON.cmd` |
| [学習順序 / Task schedule](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-pipeline-schedule-v1#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_PIPELINE_SCHEDULE.cmd` |
| [統合探索 V1（元マスク） / Integrated search V1 (original mask)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-11-integrated-multitask-v1#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_INTEGRATED.cmd` |
| [統合探索 V2（元マスク） / Integrated search V2 (original mask)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-12-integrated-multitask-v2#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_INTEGRATED.cmd` |
| [深度欠損マスク / Missing-depth mask](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-missing-mask-v1#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_DEPTH_MISSING_MASK.cmd` |
| [統合探索 V3（修正マスク・総合順位） / Integrated search V3 (corrected mask, overall ranking)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v3#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_INTEGRATED.cmd` |
| [統合探索 V4（修正マスク・タスク順位） / Integrated search V4 (corrected mask, task ranking)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v4#学習手順と参照記録--training-instructions-and-reference-experiments) | `START_INTEGRATED.cmd` |
| [統合モデルの軽量化比較 / Integrated mobile model comparison](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1#実行方法--usage) | `START_INTEGRATED.cmd` |
| [ImVisible信号識別 v3 / ImVisible signal V3](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-signal-imvisible-v3#学習手順) | `START_SIGNAL_IMVISIBLE.cmd` |

起動コマンドは切り替えたブランチで実行します。学習中の切り替えは避け、中断した場合は同じブランチ・同じコマンドで再開してください。

Run the launcher from the selected branch. Wait for active training before switching branches. Rerun the same command on the same branch to resume an interrupted run.

### ブランチ名 / Branch names

実験ブランチは `YYYY-MM-DD-実験内容-vN` で管理する。基準実装の移入元は `2026-12-01-import-godofinvoker44-main`。日付が12月5日・6日で末尾に `-bbox-height` が付く2本は、両補助タスクを使った旧角度実験の保存先。12月7日の角度V2はbbox・高さなしの別実験なので、比較対象を確認して使う。

Experiment branches use `YYYY-MM-DD-description-vN`. The imported baseline keeps its original name. The December 5 and 6 branches ending in `-bbox-height` preserve the historical angle experiments with both auxiliary tasks. The December 7 angle V2 experiments omit both tasks.

### 学習成果の保管 / Local experiment files

採用・最終・比較で参照する重み、再開用状態、選定記録と学習曲線は `.local/` に保存する。完了済み実験の未採用の中間重みは容量整理の対象。学習済みモデルの再評価には採用重みを使い、整理後に別の中間エポックを使う比較には、その重みを別に確保する必要がある。

Selected, final and comparison checkpoints, resume states, validation histories and selection records are stored under `.local/`. Intermediate checkpoints from completed runs may be pruned. Evaluation can use the retained checkpoints. Comparing a pruned epoch requires restoring its checkpoint.

## 日本語の学習記録

### 目的

歩行者用信号の状態、横断歩道の角度、単眼深度を1つのモデルで推定する研究の実験一覧。移入元の再学習を基準に、補助タスク・拡張・外部データ・角度の教師を切り分けて検証した。学習は下記の各実験ブランチで実行した。

### どんな学習を行ったか

| 実験ブランチ | 学習で変更した内容 |
| --- | --- |
| [移入元V3の再学習](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | 移入元V3を `final` で再学習し、以降の共通基準を固定 |
| [bboxとカメラ高さの補助タスク検証](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | bboxとカメラ高さの有無を2×2で切り分け |
| [明るさ・コントラスト・左右反転の比較](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | 明るさ・コントラストと左右反転を比較 |
| [信号識別v1　ImVisibleの赤・青を追加](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1) | 目視済みの外部画像で赤・青の信号教師を追加 |
| [信号識別v2　ImVisibleの無点灯を追加](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2) | 外部16枚の内訳を赤4・青4・無点灯8枚に変更 |
| [4点座標を維持した角度学習](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1) | 4点を維持し、中点座標・角度の補助損失を比較 |
| [2中点・直接角度を出力する学習](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1) | 4点回帰を2中点・直接角度・両方の出力に置換 |
| [距離帯別RMSEの効果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-zoned-rmse-v1) | bbox・カメラ高さなしの `main-only` に `0.25 × 距離帯別RMSE` を追加 |

共通データは `final`（訓練3,727枚、検証528枚、テスト1,074枚）。各試行は100エポック、seed 42／43／44、FP32（TF32無効）、自前画像32枚／更新。検証では移入元GT/rawの100エポック目の3 seed平均を参照し、角度MAE・2〜5 m深度RMSE・信号macro F1の相対改善率の平均で重みを選んだ。各READMEに実行済み条件、評価結果と起動手順へのリンクがある。

### 結果

各系統の代表構成をGT/rawの同じ自前テスト1,074枚で比較した。値は3 seed平均。各変更の効果は、各ブランチの対応する対照と比較する。

| 構成 | 2中点角度MAE (°) | 直接角度MAE (°) | 2–5 m RMSE (m) | 信号macro F1 |
| --- | --- | --- | --- | --- |
| [移入元 / Imported V3](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | 13.719 | — | 0.723 | 0.9014 |
| [Aux · main-only](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | 13.534 | — | 0.745 | 0.9057 |
| [Aux · bbox-only](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | 13.506 | — | 0.724 | 0.9006 |
| [Aug · photometric](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | 13.964 | — | 0.724 | 0.8926 |
| [Aug · photometric-flip](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | 13.883 | — | 0.787 | 0.9043 |
| [ImVisible v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1) | 13.995 | — | 0.718 | 0.8999 |
| [ImVisible v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2) | 13.611 | — | 0.734 | 0.9111 |
| [ImVisible v3 混合 / Mixed](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-signal-imvisible-v3#結果) | 13.603 | — | 0.734 | 0.9151 |
| [4点＋角度損失 / Four corners + angle loss（旧構成 / Historical）](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v2-bbox-height) | 11.612 | — | 0.738 | 0.9055 |
| [2中点＋直接角度 / Midpoints + direct angle（旧構成 / Historical）](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height) | 14.904 | 11.435 | 0.748 | 0.8810 |
| [距離帯別RMSE / Zoned depth RMSE](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-zoned-rmse-v1) | 14.501 | — | 0.735 | 0.8895 |

### 考察

旧構成（bbox・高さあり）のGT/rawでは、角度の損失を追加すると、移入元の13.719°から11.612°に改善した。信号v2では、外部画像なしの `main-only` に比べ自前macro F1が0.9057→0.9111に上がった。これらは個別実験の成績で、角度の変更と信号の変更を1つのモデルで併用した成績は評価していない。

距離帯別RMSEを加えたGT/rawでは、`main-only` に対して全体深度RMSEが2.764849→2.699780 m、10～20 mが5.365949→5.211160 mに改善した。2～5 mは0.745333→0.735448 mで、改善したのは3 seed中2つ。角度は3 seedとも悪化し、信号macro F1は0.905678→0.889519、Green再現率は78.57%→72.22%に低下した。この比較では `main-only` を統合候補として維持する。 [距離帯・クラス・seed別の結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-zoned-rmse-v1#結果)

[旧リポジトリの研究履歴](https://github.com/ryosei0905/SparseCompletion_v1) · [移入元プロジェクト](https://github.com/godofinvoker44/SparseCompletion)

## Training summary in English

### Purpose

This project studies a single model for pedestrian signal state, crosswalk orientation, and monocular depth. The imported retraining provides the control for evaluating auxiliary tasks, augmentation, external signal images, and alternative angle supervision. Training runs live on the experiment branches below.

### Training

| Experiment branch | Training change |
| --- | --- |
| [Imported V3 baseline](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | Retrain the imported V3 on `final` and fix the shared checkpoint reference |
| [Bounding box and camera height ablation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | Isolate the contributions of bbox and camera height in a 2×2 comparison |
| [Photometric and horizontal-flip augmentation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | Compare brightness and contrast changes with and without a horizontal flip |
| [Signal V1 with Red and Green ImVisible images](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1) | Add manually reviewed external Red and Green signal examples |
| [Signal V2 with No-Light ImVisible images](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2) | Change the external batch to four Red, four Green, and eight No-Light images |
| [Angle supervision with four-corner outputs](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1) | Keep four-corner regression and compare midpoint and orientation losses |
| [Native midpoint and direct-angle outputs](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1) | Replace four-corner regression with midpoint, direct-angle, or combined outputs |
| [Zoned depth RMSE](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-zoned-rmse-v1) | Add `0.25 × zoned RMSE` to the bbox-free, height-free `main-only` control |

The shared `final` split has 3,727 training, 528 validation, and 1,074 test images. Each run uses 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, and 32 in-house images per update. Checkpoints are chosen on validation by the mean relative improvement in orientation MAE, 2–5 m depth RMSE, and signal macro F1, relative to the three-seed epoch-100 GT/raw reference. Each README identifies completed runs and links to evaluation records and launch instructions.

### Results

Representative GT/raw profiles on the same 1,074-image in-house test. Values are three-seed means. Use each branch’s matched control when attributing a difference to one change.

| Profile | Midpoint angle MAE (°) | Direct angle MAE (°) | 2–5 m RMSE (m) | Signal macro F1 |
| --- | --- | --- | --- | --- |
| [移入元 / Imported V3](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | 13.719 | — | 0.723 | 0.9014 |
| [Aux · main-only](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | 13.534 | — | 0.745 | 0.9057 |
| [Aux · bbox-only](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | 13.506 | — | 0.724 | 0.9006 |
| [Aug · photometric](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | 13.964 | — | 0.724 | 0.8926 |
| [Aug · photometric-flip](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | 13.883 | — | 0.787 | 0.9043 |
| [ImVisible v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1) | 13.995 | — | 0.718 | 0.8999 |
| [ImVisible v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2) | 13.611 | — | 0.734 | 0.9111 |
| [ImVisible v3 混合 / Mixed](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-signal-imvisible-v3#結果) | 13.603 | — | 0.734 | 0.9151 |
| [4点＋角度損失 / Four corners + angle loss（旧構成 / Historical）](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v2-bbox-height) | 11.612 | — | 0.738 | 0.9055 |
| [2中点＋直接角度 / Midpoints + direct angle（旧構成 / Historical）](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height) | 14.904 | 11.435 | 0.748 | 0.8810 |
| [距離帯別RMSE / Zoned depth RMSE](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-zoned-rmse-v1) | 14.501 | — | 0.735 | 0.8895 |

### Interpretation

In the historical GT/raw setup with bbox and camera-height supervision, adding angle loss reduced the imported model's MAE from 13.719° to 11.612°. Signal V2 improved in-house macro F1 from 0.9057 to 0.9111 relative to the no-external-data main-only control. The combined effect of both changes remains an open experiment.

In matched GT/raw runs, zoned RMSE reduced overall depth RMSE from 2.764849 to 2.699780 m and 10–20 m RMSE from 5.365949 to 5.211160 m. At 2–5 m it improved two of three seeds, with a mean change from 0.745333 to 0.735448 m. Orientation regressed in all seeds, signal macro F1 fell from 0.905678 to 0.889519, and Green recall fell from 78.57% to 72.22%. The matched comparison supports retaining `main-only` for integration. [Paired results by band, class, and seed](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-zoned-rmse-v1#results)

[Previous research repository](https://github.com/ryosei0905/SparseCompletion_v1) · [Upstream project](https://github.com/godofinvoker44/SparseCompletion)

## TFLite一括変換・評価（2026-12-24） / TFLite backfill and evaluation

保存済みの105実験条件・選定重み315本について、FP32とFP16の計630本のTFLiteファイルとテスト評価記録を確認した。19ブランチを対象にした今回の追加変換に加え、以前に変換済みのモデルも含む総数である。インベントリでは630本すべてのファイルとSHA-256が照合され、各テストは自前`final`の1,074枚を使用している。[全条件の3 seed平均](reports/tflite_backfill_20261224/all_run_means.csv)・[モデル別評価](reports/tflite_backfill_20261224/all_model_metrics.csv)・[完全性の記録](reports/tflite_backfill_20261224/complete_inventory.json)。モデル本体は共有`.local`にあり、このCSVの公開だけではTFLite本体を取得できない。

代表的なGT/rawのFP16結果（3 seed平均、同じtest 1,074枚）：

| 構成 | 2中点角度MAE ↓ | 2～5 m深度RMSE ↓ | 信号macro F1 ↑ | 平均容量 |
| --- | ---: | ---: | ---: | ---: |
| `main-only` | 13.534° | 0.7456 m | 0.9057 | 11.48 MB |
| 前半dilation V1 | 13.710° | 0.7277 m | 0.8874 | 11.48 MB |
| 後半dilation V2 | 15.068° | 0.7138 m | 0.8974 | 11.48 MB |
| 最終段の一層だけ軽量化 | 13.749° | 0.7283 m | 0.8941 | 11.47 MB |
| 前半2段だけ軽量化 | 15.202° | 0.7390 m | 0.8842 | 8.15 MB |
| 全4段軽量型の後半幅縮小 | 14.426° | 0.7498 m | 0.8813 | 7.92 MB |

FP16とFP32の3 seed平均の差は、集計できた条件では角度MAE最大0.081°、2～5 m深度RMSE最大0.0059 m、信号macro F1最大0.0031だった。旧記録の「FP16で154/315本に深度差の警告」は、161本の判定欄が空白だったため、全件の割合としては不適切だった。今回の再変換では、深度マップを出力する306本のうちFP16で304本、FP32で1本に3画像の画素差警告が出た。集計指標が近くても、局所的な出力差は残る。入口距離回帰の2ブランチにあった12件の一時ソース不一致は学習時のソースで再評価し、今回の全件監査でも不一致0件、主要指標の変化0だった。[再変換・再評価の全記録](reports/tflite_rerun_20261224/README.md)。スマートフォンでの処理時間は、この一括評価では測定していない。

The inventory covers 105 runs, 315 selected checkpoints, and 630 FP32/FP16 TFLite models. All files and hashes were matched to records, and each test used the 1,074-image in-house `final` split. See the [previous run means](reports/tflite_backfill_20261224/all_run_means.csv), [per-model metrics](reports/tflite_backfill_20261224/all_model_metrics.csv), and [inventory audit](reports/tflite_backfill_20261224/complete_inventory.json). Model binaries remain in shared `.local` storage. The old claim of 154/315 FP16 depth flags was incomplete because 161 flag fields were blank. The new export checked all 306 models with dense depth and flagged 304 FP16 models and one FP32 model on three images. Aggregate metrics can remain close despite local output differences. The 12 temporary-source warnings in two entrance-regression branches were resolved; the new full audit found zero source mismatches and zero change in reported key metrics. [Complete re-export and re-evaluation](reports/tflite_rerun_20261224/README.md). This evaluation did not measure phone latency.

## 追加実験の評価結果 / Additional experiment results

### 深度デコーダーのチャネル幅 / Depth-decoder channel width

保存済みの`main-only`（4段: 256・128・64・32）に対し、4段を維持して192・96・48・24へ狭めた。GT/raw・各100エポック・3 seed、同じ自前テスト1,074枚の平均では、パラメータが570.4万→489.8万（14.1%減）、2～5 mの画素深度RMSEが0.7453→0.7330 m、信号macro F1が0.9057→0.9077。一方、2中点角度MAEは13.534→14.672°へ**全seedで悪化**した。Green再現率は78.57%→84.13%、Red再現率は83.54%→79.42%。FP32・FP16 TFLiteの容量はそれぞれ21.77→18.69 MiB、10.95→9.41 MiB。FP16の3枚による変換確認では深度出力差の警告があり、全テスト精度と実機速度は未測定。角度を重視する現状ではこの75%幅を採用しない。50%幅とほかの教師条件は未学習。[方法・seed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-decoder-width-v1#結果)

Against the saved four-stage `main-only` control, narrowing decoder channels to 192/96/48/24 cut parameters by 14.1%. Across three 100-epoch GT/raw seeds on the same 1,074-image test, 2–5 m pixel RMSE changed from 0.7453 to 0.7330 m and signal macro F1 from 0.9057 to 0.9077, while midpoint-derived angle MAE worsened from 13.534° to 14.672° in every seed. FP32/FP16 TFLite sizes fell from 21.77/10.95 to 18.69/9.41 MiB. FP16 depth drift was flagged on the three-image conversion check; full-test FP16 accuracy and phone latency remain unmeasured. Do not adopt this 75% width for an angle-focused model. The 50% width and other teacher conditions are untrained. [Method and per-seed results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-decoder-width-v1#results)

### 軽量深度デコーダーの後半幅 / Selective width of the lightweight depth decoder

`main-only`と既存4段軽量型を対照に、軽量デコーダーの後半2段だけを64・32から48・24チャネルへ削減した。GT/raw・100エポック×3 seed・同じテスト1,074枚では、2中点角度MAEが13.534／13.981／**14.418°**、2～5 m画素深度RMSEが0.7453／0.7404／**0.7499 m**、入口距離MAEが1.391／1.270／**1.423 m**、信号macro F1が0.9057／0.8911／**0.8813**（順に`main-only`／既存軽量型／今回）。赤・無点灯を青と誤判定した件数は3 seed合計で8／9／**16件**。追加のパラメータ削減は既存軽量型から0.15%だけで、角度とF1は暫定許容幅を超えて悪化したため採用しない。TFLite・実機速度は未評価。 [目的・方法・seed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-selective-width-v1#結果)

Against matched main-only and four-stage lightweight controls, only the final two lightweight-decoder stages were narrowed from 64/32 to 48/24 channels. Across three GT/raw 100-epoch seeds on the same 1,074-image test, the two-point angle MAE was 13.534/13.981/**14.418°**, near-depth RMSE 0.7453/0.7404/**0.7499 m**, predicted-entrance MAE 1.391/1.270/**1.423 m**, and signal macro F1 0.9057/0.8911/**0.8813** (main-only/existing lightweight/proposed). False-Green predictions totaled 8/9/**16** across the three seeds. Parameters fell only 0.15% beyond the existing lightweight decoder; angle and F1 exceeded the provisional degradation margins, so this width reduction is not adopted. TFLite and device latency remain unmeasured. [Method and per-seed results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-selective-width-v1#results)

### 前半2段だけの軽量深度デコーダー / Coarse-stage lightweight depth decoder

`main-only`から深度デコーダーの前半`up1`・`up2`だけを既存の軽量型へ変更し、後半`up3`・`up4`を従来型に残した。GT/raw・100エポック×3 seed・同じtest 1,074枚では、パラメータ数は基準570.4万／全4段軽量型394.2万／今回404.4万。2中点角度MAEは13.534／13.981／**15.183°**、2～5 m深度RMSEは0.7453／0.7404／**0.7390 m**、入口距離MAEは1.3907／1.2698／**1.2747 m**、信号macro F1は0.9057／0.8911／**0.8824**（同順）。赤・無点灯をGreenと誤判定した件数も3 seed合計で8／9／16件。近距離深度の改善に対して角度と信号の悪化が大きく、採用しない。TFLite・実機速度は未評価。他の3教師条件は未学習。[方法・seed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-hybrid-v1#結果)

Only the first two depth-decoder stages were replaced by the existing lightweight blocks, keeping the later stages standard. In matched GT/raw 100-epoch, three-seed runs on the same 1,074-image test, parameters were 5.704/3.942/4.044 million for main-only/fully lightweight/hybrid. Midpoint angle MAE was 13.534/13.981/**15.183°**, 2–5 m depth RMSE 0.7453/0.7404/**0.7390 m**, predicted-entrance MAE 1.3907/1.2698/**1.2747 m**, and signal macro F1 0.9057/0.8911/**0.8824**. False Green predictions totaled 8/9/16 across three seeds. The small near-depth gain does not offset angle and signal regression; do not adopt. TFLite and phone speed are unmeasured; other conditions are untrained. [Method and per-seed results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-hybrid-v1#results)

### 最終深度アップ段の一層を軽量化 / Separable final depth convolution

`main-only`の最終アップ段`up4`にある2つ目の3×3畳み込みだけを深度方向3×3＋1×1へ置換。GT/raw・100エポック×3 seed・同じtest 1,074枚では、パラメータ数570.4万→569.6万（0.14%減）、2～5 m深度RMSEは0.7453→0.7284 m、2中点角度MAEは13.534→13.745°、信号macro F1は0.9057→0.8941。Green precisionは0.9268→0.9388、recallは0.7857→0.7302。赤・無点灯をGreenと誤る件数は3 seed合計8→6件に減ったが、Greenの見逃しは増えた。精度の交換条件と、TFLite・実機速度を測定してから採否を決める。入口距離は未評価。他の3教師条件は未学習。[seed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-final-conv-v1#結果)

Replacing only the second 3×3 convolution in main-only's final up-block with depthwise 3×3 plus pointwise 1×1 reduced parameters from 5.704 to 5.696 million (0.14%). Across matched GT/raw 100-epoch, three-seed runs on the same 1,074-image test, 2–5 m depth RMSE changed from 0.7453 to 0.7284 m, midpoint angle MAE from 13.534° to 13.745°, and signal macro F1 from 0.9057 to 0.8941. Green precision rose from 0.9268 to 0.9388 while recall fell from 0.7857 to 0.7302. False Green predictions fell from 8 to 6 across seeds, but more actual Green images were missed. TFLite accuracy and device latency remain unmeasured, as does entrance distance. The other three conditions are untrained. [Per-seed results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-final-conv-v1#results)

### 深度デコーダーの拡張畳み込み / Dilated depth decoder

`main-only`のEfficientNet-B0と4段深度デコーダーを対照に、最初の2段の3×3畳み込み各1層だけをdilation 2にした。GT/raw・各100エポック・seed 42/43/44、自前テスト1,074枚の平均では、2～5 mの画素深度RMSEが0.7453→0.7277 mと1.76 cm改善した。一方、2中点角度MAEは13.534→13.722°、全距離の画素深度RMSEは2.7648→2.7763 m、信号macro F1は0.9057→0.8874に悪化した。近距離深度は1 seedで悪化し、信号F1は3 seedすべてで悪化した。パラメータ数は変わらず、TFLite・実機速度と入口距離誤差は未測定。3タスクの採用候補にはしない。ほかの3教師条件は未学習。 [実験方法・seed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-dilated-decoder-v1#結果)

Changing only one 3×3 convolution in each of the first two depth-decoder stages to dilation 2 reduced 2–5 m pixel RMSE from 0.7453 to 0.7277 m against the matched `main-only` control. Across three GT/raw 100-epoch seeds and 1,074 held-out images, midpoint angle MAE increased from 13.534° to 13.722°, all-range pixel RMSE from 2.7648 to 2.7763 m, and signal macro F1 fell from 0.9057 to 0.8874. One seed regressed in near-depth error and all three regressed in signal F1. Parameter count is unchanged; TFLite/phone speed and entrance-distance error were not measured. Do not adopt it for the joint model. The other three teacher conditions remain untrained. [Method and per-seed results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-dilated-decoder-v1#results)

### 深度デコーダー後半の拡張畳み込み / Later-stage dilated depth decoder

V1と変更位置だけを替え、`up3`・`up4`の最初の3×3畳み込みをdilation 2にした。`main-only`と同じGT/raw・100エポック×3 seed・test 1,074枚では、2～5 m画素深度RMSEが0.7453→0.7138 mへ3.16 cm改善し、V1の0.7277 mも上回った。一方、2中点角度MAEは13.534→15.070°、全距離RMSEは2.7648→2.8261 m、信号macro F1は0.9057→0.8974に悪化。Green再現率も0.7857→0.7143へ低下した。近距離深度は全seedで改善したが、角度はseed 43で大きく悪化したため、3タスクの採用候補にはしない。入口距離、TFLite・実機速度は未評価。他の3教師条件は未学習。 [seed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-dilated-decoder-v2#結果)

Moving dilation 2 from V1's `up1`/`up2` to the first 3×3 convolution of `up3`/`up4` reduced 2–5 m pixel RMSE from 0.7453 to 0.7138 m against matched main-only, also improving on V1's 0.7277 m. Across three GT/raw 100-epoch seeds and the same 1,074-image test, midpoint angle MAE rose from 13.534° to 15.070°, all-range RMSE from 2.7648 to 2.8261 m, and signal macro F1 fell from 0.9057 to 0.8974. Green recall fell from 0.7857 to 0.7143. All seeds improved in near-depth RMSE, but seed 43 regressed markedly in angle. Do not adopt for the joint model. Entrance distance, TFLite and phone speed remain unmeasured; other teacher conditions are untrained. [Per-seed results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-dilated-decoder-v2#results)

### RGBとHSVの比較 / RGB versus HSV input

bbox・高さなしの `main-only` を対照に、入力をHSVへ変更。GT/raw・各100エポック・3 seed、自前テスト1,074枚で、2〜5 mの画素RMSEは0.7453→0.7705 m、2中点角度MAEは13.534→15.807°、信号macro F1は0.9057→0.7004となり、いずれも全seedで悪化した。Green F1は0.8487→0.4706。正解位置から読む2〜5 mの入口MAEは0.7424→0.7495 m（227箇所、改善1/3 seed）。今回の比較ではRGBを採用する。 [クラス別・seed別の結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-input-color-space-hsv-v1#結果)

Switching the matched `main-only` inputs from RGB to HSV increased 2–5 m pixel RMSE (0.7453→0.7705 m) and midpoint-derived angle MAE (13.534→15.807°), and lowered signal macro F1 (0.9057→0.7004) in all three GT/raw seeds on the 1,074-image test set. Green F1 fell from 0.8487 to 0.4706. MAE at 227 annotated near entrances increased from 0.7424 to 0.7495 m, with one seed improving. Retain RGB. [Results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-input-color-space-hsv-v1#results)

### 深度デコーダーへの彩度・明度の追加 / Saturation and value for depth

RGB入力を維持し、深度デコーダーの最終段に彩度Sと明度Vを追加（64パラメータ）。同条件の `main-only` と比較したGT/raw・各100エポック・3 seed、自前テスト1,074枚では、2〜5 mの画素RMSEは0.7453→0.7241 mと全seedで改善。一方、正解入口227箇所のMAEは0.7424→0.8105 m、2中点角度MAEは13.534→14.333°、信号macro F1は0.9057→0.8893と悪化した。入口距離と他タスクを合わせてRGBを維持する。 [クラス別・seed別の結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-hsv-fusion-v1#結果)

Adding saturation and value only to the depth decoder (64 parameters) reduced 2–5 m pixel RMSE from 0.7453 to 0.7241 m in a matched GT/raw comparison against `main-only` (three 100-epoch runs, 1,074 test images). MAE at 227 annotated entrances increased from 0.7424 to 0.8105 m, angle MAE from 13.534 to 14.333°, and signal macro F1 fell from 0.9057 to 0.8893. Retain the RGB control for joint performance. [Results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-hsv-fusion-v1#results)

### 軽量深度デコーダーの3段化 / Three-stage lightweight depth decoder

GT/raw・各100エポック・3 seed。4段→3段で全距離の画素RMSEは1.699→1.672 m。自前テスト1,074枚の2〜5 mでは画素RMSEが0.690→0.712 m、推定入口のMAEが0.932→1.061 m、P90が2.142→2.474 m（227箇所）。入口のMAE・P90は全seedで悪化し、パラメータ削減は0.10%。2中点由来の角度MAEは8.295→8.673°、自前信号macro F1は0.9342→0.9292。近距離を優先して4段を残す。 [評価結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-decoder-three-stage-v1#結果)

Across three GT/raw seeds, the three-stage decoder improved all-range pixel RMSE (1.699→1.672 m) but increased 2–5 m predicted entrance MAE (0.932→1.061 m) and P90 (2.142→2.474 m) in every seed. Parameters fell by 0.10%. The four-stage lightweight model remains the candidate for near-range use. [Results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-decoder-three-stage-v1#results)

### 学習時だけ深度マップを使う入口距離回帰 / Dense supervision for entrance regression

GT/raw・各100エポック・3 seed。同じ入口距離回帰ヘッドで、画素の深度損失を学習時だけ加えた。2〜5 mの222入口では、MAEが1.255→1.247 m（改善1/3 seed）、RMSEが2.037→2.066 m、P90が3.338→3.205 m。推論時は両構成とも3,717,052パラメータ。同条件で4段軽量深度マップ版はMAE 0.918 m・P90 1.906 m。 [評価結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-entrance-dense-supervision-v1#結果)

Across three GT/raw seeds, auxiliary depth-map supervision lowered scalar-regression entrance MAE from 1.255 to 1.247 m and P90 from 3.338 to 3.205 m on the same 222 near entrances. RMSE increased from 2.037 to 2.066 m, and only one seed improved in MAE. The matched lightweight depth map scored 0.918 m MAE and 1.906 m P90. [Results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-entrance-dense-supervision-v1#results)

### 既報の追加実験 / Previous additional experiments

入口距離を直接回帰する統合版のGT/rawは3 seedで完了。共通の検証選定・自前テスト1,074枚で、2〜5 mの222入口のMAEは単独回帰1.386 m、統合直接回帰1.255 m、統合深度マップ0.918 m。P90は順に3.714、3.338、1.906 m。統合深度マップからパラメータは394.8万→371.7万（5.8%減）、2中点角度MAEは8.934→8.342°、自前信号macro F1は0.9289→0.9274、ImVisibleは0.9201→0.9185。近距離誤差を優先する候補は統合深度マップ。 [3対照との揃えた比較](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-integrated-depth-entrance-regression-v1#結果)

Integrated entrance regression completed GT/raw for three seeds. With common validation selection, 2–5 m entrance MAE was 1.386 m for standalone scalar, 1.255 m for integrated scalar, and 0.918 m for integrated dense across 222 entrances. P90 was 3.714, 3.338, and 1.906 m respectively. Scalar reduced parameters by 5.8% versus the integrated depth map, which retained lower near-distance error in all three seeds. [Matched comparisons](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-integrated-depth-entrance-regression-v1#results)

入口距離の直接回帰では、GT/rawの3 seedを各100エポック学習し、入口距離を使う同じ検証スコアで `main-only` と回帰版の重みを選んだ。自前1,074枚のテストでは入口645箇所のMAEが2.276→1.680 m、角度MAEが13.243→9.318°、信号macro F1が0.8977→0.9190に改善し、パラメータが34.9%減った。2〜5 mの222箇所では入口MAEが1.284→1.386 m、P90が3.342→3.714 mに悪化した。ここでの深度指標は入口ごとの距離誤差。 [距離帯・信号クラス・seed別の結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-depth-entrance-distance-regression-v1#結果)

Direct entrance-distance regression completed GT/raw at 100 epochs for three seeds. With matched validation selection, the 1,074-image test gave an all-range entrance MAE of 2.276→1.680 m over 645 entrances, a point-angle MAE of 13.243→9.318°, and a signal macro F1 of 0.8977→0.9190. Parameters fell by 34.9%. Across 222 entrances at 2–5 m, MAE increased from 1.284 to 1.386 m and P90 from 3.342 to 3.714 m. These are per-entrance distance errors. [Detailed results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-depth-entrance-distance-regression-v1#results)

GT/rawの100エポック目で、勾配の方向を3 seed・各20バッチで比較した。エンコーダーのタスク対の衝突は `main-only` と距離帯別RMSE版の両方で69/180（38.3%）。勾配ノルムの平均は深度が信号の約548〜627倍で、学習終盤では方向の衝突より勾配の大きさの差が目立った。PCGrad本学習のテスト値は未取得。 [勾配診断の結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-pcgrad-main-only-v1#結果)

At epoch 100, the paired GT/raw diagnostic used three seeds and 20 matching batches per seed. Main-only and zoned RMSE each had 69/180 negative encoder task-pair cosines (38.3%). The mean encoder gradient norm for depth was roughly 548–627 times that for signal. This is an end-of-training diagnostic, with PCGrad test results pending. [Gradient diagnostic results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-pcgrad-main-only-v1#results)

以下は自前finalテスト1,074枚のGT/raw、3 seed平均。各READMEには保存済みの他条件も掲載した。bbox-heightはbbox・高さありの旧構成、12/07の角度V1/V2はbbox・高さなし。統合V1/V2は元のマスク、統合V3/V4は修正マスクを使用する。旧統合からの再利用やV3/V4の共通順位1は、各READMEの比較表で確認できる。

The table contains three-seed GT/raw means on the 1,074-image final test set. Other evaluated conditions are in the experiment READMEs. Historical bbox-height studies use both auxiliary tasks. The December 7 angle studies omit both. Integrated V1/V2 use the original mask, and V3/V4 use corrected masking. Reused checkpoints and shared configurations are identified in the experiment tables.

| 実験 / Experiment | 構成 / Profile | 2点角度 MAE (°) | 直接角度 MAE (°) | 2–5 m RMSE (m) | 信号 macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| [元画像と左右反転の併用 / Paired horizontal-flip augmentation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-augmentation-v2#結果--results) | paired-full | 15.919 | — | 0.7736 | 0.8972 |
| [4点の補助損失 V1 / Four-point losses V1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1#結果) | angle | 13.082 | — | 0.7302 | 0.8923 |
| [4点の補助損失 V1 / Four-point losses V1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1#結果) | midpoint | 14.371 | — | 0.7180 | 0.8955 |
| [4点の補助損失 V1 / Four-point losses V1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1#結果) | midpoint-angle | 12.840 | — | 0.7571 | 0.8996 |
| [4点と直接角度 V2 / Four points and direct angle V2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v2#結果) | four-point-direct | 11.677 | 9.019 | 0.7369 | 0.8908 |
| [2中点・直接角度 V1 / Native midpoint and angle V1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1#結果) | angle | — | 14.307 | 0.7293 | 0.9041 |
| [2中点・直接角度 V1 / Native midpoint and angle V1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1#結果) | midpoint | 18.038 | — | 0.7213 | 0.8959 |
| [2中点・直接角度 V1 / Native midpoint and angle V1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1#結果) | midpoint-angle | 17.005 | 13.185 | 0.7321 | 0.8815 |
| [2中点と独立角度 V2 / Native midpoint and angle V2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v2#結果) | midpoint-derived | 13.642 | — | 0.7497 | 0.9037 |
| [2中点と独立角度 V2 / Native midpoint and angle V2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v2#結果) | midpoint-derived-direct | 12.720 | 8.946 | 0.7152 | 0.9016 |
| [格子4点 V1 / Spatial four-point head V1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-spatial-grid-v1#結果) | spatial-grid | 15.908 | — | 0.7430 | 0.8973 |
| [格子4点と直接角度 V2 / Spatial four-point and direct angle V2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-spatial-grid-v2#結果) | grid-angle | 14.767 | — | 0.7428 | 0.8974 |
| [格子4点と直接角度 V2 / Spatial four-point and direct angle V2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-spatial-grid-v2#結果) | grid-direct | 11.875 | 8.557 | 0.7573 | 0.8876 |
| [近距離深度の重み付け / Near-range depth weighting](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-08-depth-near-range-v1#結果) | near-2x | 13.210 | — | 0.6947 | 0.9022 |
| [入口の局所深度損失 / Local entrance-depth loss](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-entrance-loss-v1#結果) | entrance-only | 13.826 | — | 0.7197 | 0.9006 |
| [軽量深度デコーダー / Lightweight depth decoder](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-lightweight-v1#結果) | lightweight | 13.981 | — | 0.7404 | 0.8911 |
| [深度デコーダー前半の拡張畳み込み / Early-stage dilation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-dilated-decoder-v1#結果) | up1/up2 | 13.722 | — | 0.7277 | 0.8874 |
| [深度デコーダー後半の拡張畳み込み / Later-stage dilation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-dilated-decoder-v2#結果) | up3/up4 | 15.070 | — | 0.7138 | 0.8974 |
| [軽量深度デコーダーの後半幅 / Selective width of lightweight decoder](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-selective-width-v1#結果) | selective-width | 14.418 | — | 0.7499 | 0.8813 |
| [前半2段だけの軽量深度デコーダー / Coarse-stage lightweight depth decoder](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-hybrid-v1#結果) | hybrid | 15.183 | — | 0.7390 | 0.8824 |
| [最終深度アップ段の一層を軽量化 / Separable final depth convolution](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-23-depth-lightweight-final-conv-v1#結果) | final-conv | 13.745 | — | 0.7284 | 0.8941 |
| [モバイル向けエンコーダー / Mobile encoders](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-encoder-comparison-v1#結果) | mobilenetv2_100 | 14.677 | — | 0.7203 | 0.8615 |
| [モバイル向けエンコーダー / Mobile encoders](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-encoder-comparison-v1#結果) | mobilenetv3_small_100 | 17.675 | — | 0.7797 | 0.6897 |
| [モバイル向けエンコーダー / Mobile encoders](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-encoder-comparison-v1#結果) | mobilenetv4_conv_small | 14.127 | — | 0.7955 | 0.6813 |
| [モバイル向けエンコーダー / Mobile encoders](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-encoder-comparison-v1#結果) | mobileone_s0 | 14.116 | — | 0.7593 | 0.9079 |
| [モバイル向けエンコーダー / Mobile encoders](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-encoder-comparison-v1#結果) | tf_efficientnet_lite0 | 14.395 | — | 0.7343 | 0.8891 |
| [学習順序 / Task schedule](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-pipeline-schedule-v1#結果) | joint-from-start | 13.728 | — | 0.7127 | 0.8987 |
| [統合探索 V1（元マスク） / Integrated search V1 (original mask)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-11-integrated-multitask-v1#結果) | bff2d04da83bd7228a6b (imvisible-v2 / four-point-direct / near-2x) | 10.568 | 7.884 | 0.6520 | 0.9159 |
| [統合探索 V1（元マスク） / Integrated search V1 (original mask)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-11-integrated-multitask-v1#結果) | c45ac4469f8fb3f4098a (none / midpoint-direct / entrance) | 10.886 | 8.298 | 0.7353 | 0.8868 |
| [統合探索 V1（元マスク） / Integrated search V1 (original mask)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-11-integrated-multitask-v1#結果) | d21508ea0eae35a732a4 (imvisible-v1 / grid-direct / uniform) | 11.493 | 8.153 | 0.7409 | 0.9082 |
| [統合探索 V2（元マスク） / Integrated search V2 (original mask)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-12-integrated-multitask-v2#結果) | bff2d04da83bd7228a6b (imvisible-v2 / four-point-direct / near-2x) | 10.568 | 7.884 | 0.6520 | 0.9159 |
| [統合探索 V2（元マスク） / Integrated search V2 (original mask)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-12-integrated-multitask-v2#結果) | b9f6f284ff2ae6c061c5 (imvisible-v1 / midpoint-direct / uniform) | 10.845 | 8.075 | 0.7429 | 0.9035 |
| [統合探索 V2（元マスク） / Integrated search V2 (original mask)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-12-integrated-multitask-v2#結果) | c45ac4469f8fb3f4098a (none / midpoint-direct / entrance) | 10.886 | 8.298 | 0.7353 | 0.8868 |
| [統合探索 V2（元マスク） / Integrated search V2 (original mask)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-12-integrated-multitask-v2#結果) | 0c74447ac61a7cdab97c (none / grid-direct / entrance) | 11.302 | 7.844 | 0.7351 | 0.8997 |
| [統合探索 V2（元マスク） / Integrated search V2 (original mask)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-12-integrated-multitask-v2#結果) | d21508ea0eae35a732a4 (imvisible-v1 / grid-direct / uniform) | 11.493 | 8.153 | 0.7409 | 0.9082 |
| [深度欠損マスク / Missing-depth mask](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-missing-mask-v1#結果) | missing-mask-corrected | 10.081 | — | 0.7398 | 0.9389 |
| [統合探索 V3（修正マスク・総合順位） / Integrated search V3 (corrected mask, overall ranking)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v3#結果) | 225dc4fbfc54de6f1c47 (imvisible-v2 / four-point-direct / near-2x) | 8.110 | 6.473 | 0.7331 | 0.9352 |
| [統合探索 V4（修正マスク・タスク順位） / Integrated search V4 (corrected mask, task ranking)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v4#結果) | 225dc4fbfc54de6f1c47 (imvisible-v2 / four-point-direct / near-2x) | 8.110 | 6.473 | 0.7331 | 0.9352 |
| [統合探索 V4（修正マスク・タスク順位） / Integrated search V4 (corrected mask, task ranking)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v4#結果) | be08ed204bff53cf5c09 (imvisible-v1 / midpoint-direct / uniform) | 8.741 | 6.691 | 0.7359 | 0.9332 |
| [統合探索 V4（修正マスク・タスク順位） / Integrated search V4 (corrected mask, task ranking)](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v4#結果) | 3498d9f58b24f939cd76 (none / grid-direct / entrance) | 8.794 | 6.529 | 0.7483 | 0.9330 |
| [統合モデルの軽量化比較 / Integrated mobile model comparison](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1#結果) | MobileOne-S0 / standard | 9.084 | 7.046 | 0.7240 | 0.9092 |
| [統合モデルの軽量化比較 / Integrated mobile model comparison](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1#結果) | EfficientNet-B0 / lightweight | 8.295 | 6.334 | 0.6900 | 0.9342 |
| [統合モデルの軽量化比較 / Integrated mobile model comparison](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1#結果) | MobileOne-S0 / lightweight | 9.181 | 7.281 | 0.7530 | 0.9195 |

[ImVisible信号識別v3 / ImVisible signal V3](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-signal-imvisible-v3#結果) のGT/rawは3 seedで評価済み。v2の分離方式と比較し、自前のGreen適合率は89.74%→93.86%、再現率は83.33%→82.54%、macro F1は0.9111→0.9151。ImVisibleのmacro F1は0.9008→0.9012、Red再現率は88.66%→85.25%だった。自前の2点角度・2～5 m深度は平均でほぼ同じ。外部Red再現率とseed間差を踏まえ、統合候補ではv2の分離方式を維持する。

Signal V3 completed GT/raw evaluation. Against V2, in-house Green precision improved from 89.74% to 93.86% while recall changed from 83.33% to 82.54%. ImVisible macro F1 remained near 0.901 and Red recall declined from 88.66% to 85.25%. Near-range depth and point-angle MAE were essentially unchanged on average. The existing integration candidate retains the V2 separate pass.

### 考察 / Interpretation

画像拡張V2のGT/rawでは、元画像と左右反転を併用し明るさ・コントラストを調整した `paired-full` を、同じ `main-only` と比較した。2点角度MAEは13.534°から15.919°、全距離RMSEは2.7648 mから2.9342 m、2〜5 m RMSEは0.7453 mから0.7736 m、信号macro F1は0.9057から0.8972に変化した。角度と全距離RMSEは3 seedすべてで悪化した。結果には1エポックの更新回数が116回から233回に増えた影響も含まれる。

Paired augmentation V2 compared `paired-full` against the matched GT/raw `main-only` control. Two-point angle MAE rose from 13.534° to 15.919°, overall depth RMSE from 2.7648 m to 2.9342 m, and 2–5 m RMSE from 0.7453 m to 0.7736 m. Signal macro F1 fell from 0.9057 to 0.8972. Angle and overall depth worsened in all three paired seeds. The comparison also changes the update count from 116 to 233 per epoch.

共通1位を対照にしたエンコーダー・デコーダー比較では、EfficientNet-B0と軽量デコーダーの構成で推論パラメータが30.9%減り、2〜5 m RMSEが0.7331 mから0.6900 mに改善した。2点角度MAEは8.110°から8.295°、自前信号macro F1は0.9352から0.9342、ImVisible macro F1は0.9247から0.9200。GT/raw・各3 seedのPyTorch評価。学習済みB0＋軽量デコーダーのFP32・FP16の評価を下に掲載した。

With the shared Integrated V3/V4 winner as the control, retaining EfficientNet-B0 and using the lightweight decoder reduced inference parameters by 30.9% and improved the 2–5 m RMSE from 0.7331 m to 0.6900 m. Two-point angle MAE changed from 8.110° to 8.295°. In-house signal macro F1 changed from 0.9352 to 0.9342, and ImVisible macro F1 from 0.9247 to 0.9200. These are three-seed GT/raw PyTorch test means. The following section reports the trained B0 lightweight decoder in both TFLite formats.

GT/rawの近距離重み付けは、元のmain-onlyに対し2～5 m RMSEを0.7453 mから0.6947 mに改善した。欠損マスクの単独変更は、2点角度MAEを13.534°から10.081°、信号macro F1を0.9057から0.9389に改善した。統合の修正マスク条件は修正マスクの対照と比較する。

For GT/raw, near-range weighting improved 2–5 m RMSE from 0.7453 m to 0.6947 m against the original main-only control. Changing only the depth mask improved the angle MAE from 13.534° to 10.081° and macro F1 from 0.9057 to 0.9389. Compare corrected-mask integrated runs against the corrected-mask control.

統合モデルの左右反転テストでは、B0＋軽量デコーダーの2〜5 m RMSEが元画像0.690 m、反転のみ1.713 m、元と反転の予測平均1.107 mだった。共通1位も同じ傾向で、平均による近距離深度の悪化は両構成・全seedで確認した。 [左右反転テストの全成績](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1#左右反転を使ったテスト--horizontal-flip-inference)

For B0 with the lightweight decoder, near-depth RMSE was 0.690 m on original inputs, 1.713 m on flipped inputs, and 1.107 m for the average of aligned predictions. The shared winner showed the same pattern. Averaging increased near-depth RMSE for every seed of both configurations. Re-evaluating against mirrored ground truth reproduced near-depth RMSE and point-angle MAE within numerical precision for all six checkpoints.

B0＋軽量デコーダーでは、GTが2〜5 mの画素を5 m以上と推定した割合が6.82%から14.61%へ増えた（画像・seed平均）。固定テストは撮影セッション単位で学習と分離されている。テストの撮影日5日は学習にも含まれる。 [反転時の誤差方向と固定分割](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1#左右反転を使ったテスト--horizontal-flip-inference)

For B0 with the lightweight decoder, the image-wise share of pixels with sensor depth 2–5 m predicted at 5 m or farther increased from 6.82% to 14.61%. The test sessions are held out, while all five test dates also appear in training.

### 信号の危険なGreen誤判定への罰則 / False-Green penalty (2026-12-27)

[Experimental branch](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-27-signal-cost-sensitive-v1) — GT/raw only; 3 seeds ×100 epochs. Add a class-balanced 0.5-weight penalty on Green probability for Red/No-Light samples, keeping the architecture and protocol unchanged.

| Metric (3-seed mean) | Main-only | Candidate PyTorch | FP32 | FP16 |
|---|---:|---:|---:|---:|
| Point-derived angle MAE (°) ↓ | 13.534 | 14.075 | 14.075 | 14.083 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.720595 | 0.720600 | 0.720566 |
| Signal macro F1 ↑ | 0.90568 | 0.91358 | 0.91358 | 0.91358 |
| Red→Green (sum of 3 seeds) ↓ | 3 | 2 | 2 | 2 |
| No-Light→Green (sum of 3 seeds) ↓ | 5 | 8 | 8 | 8 |

日本語: 目的は危険なGreen誤判定抑制。GT/rawの300エポック、選定epoch 60/75/80、1,074枚のテスト、FP32/FP16全6モデルの変換後評価を完了。他条件は未実施。総false-Greenは8→10に増えたため目的を達成せず、採用保留。FP32の深度比較基準超過0/3、FP16 3/3。実機速度は未測定。

English: All 300 epochs, selection (60/75/80), fixed 1,074-image tests and six post-conversion evaluations completed; other conditions untested. Combined false-Green predictions increased 8→10 despite better macro F1 and near-depth RMSE. Counts are repeated seed-frame predictions. FP32 exceeded the depth-drift criterion in 0/3 pairs, FP16 in 3/3; no handset latency measurement. Do not adopt on these metrics alone.


### 信号ヘッドへの中間特徴入力 / Signal head with intermediate features (2026-12-27)

[Experimental branch](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-27-signal-multiscale-head-v1). Concatenate pooled features from three encoder stages only for the signal head; parameter count 5,704,228→5,825,316 (+2.1%).

| Metric / 指標 (3-seed mean) | main-only | PyTorch | FP32 | FP16 |
|---|---:|---:|---:|---:|
| Point-derived angle MAE (°) ↓ | 13.534 | 15.342 | 15.342 | 15.350 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.739783 | 0.739813 | 0.739291 |
| Signal macro F1 ↑ | 0.90568 | 0.91095 | 0.91095 | 0.91164 |
| Green precision ↑ | 0.92679 | 0.95539 | 0.95539 | 0.95539 |
| Green recall ↑ | 0.78571 | 0.77778 | 0.77778 | 0.77778 |
| Red→Green (3-seed sum) ↓ | 3 | 2 | 2 | 2 |
| No-Light→Green (3-seed sum) ↓ | 5 | 3 | 3 | 3 |

日本語: GT/rawのみ3seed×100、選定epoch 72/52/54、固定テスト1,074枚・FP32/FP16全6モデルの評価完了。他条件は未実施。false-Green合計8→5、Green precision改善だが角度MAE全seed悪化。小信号別評価なし。FP32深度基準超過0/3、FP16 3/3。実機速度は未測定。

English: 300 epochs, validation-based selection (72/52/54), 1,074-image tests and all six TFLite evaluations completed; no other conditions run. Combined false-Green 8→5 (repeated seed-frame predictions), but angle MAE worsened in all seeds. No size-stratified signal evidence. FP32 depth-drift flags 0/3, FP16 3/3. Handset performance untested.


### 手前2点の座標損失を重視 / Near-point coordinate loss weighting (2026-12-27)

[Experimental branch](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-27-angle-near-point-weight-v1). Double L1 weights of near-side points 2 and 3, normalize by mean weight; same architecture and protocol.

| Metric / 指標 (3-seed mean) | main-only | PyTorch | FP32 | FP16 |
|---|---:|---:|---:|---:|
| Point-derived angle MAE (°) ↓ | 13.534 | 14.195 | 14.195 | 14.197 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.774715 | 0.774745 | 0.774703 |
| Signal macro F1 ↑ | 0.90568 | 0.89643 | 0.89643 | 0.89643 |
| Red→Green (3-seed sum) ↓ | 3 | 5 | 5 | 5 |
| No-Light→Green (3-seed sum) ↓ | 5 | 7 | 7 | 7 |

日本語: GT/rawのみ300エポック、選定64/82/79、固定1,074枚のテストおよびFP32/FP16全6モデルの評価完了。他条件は未実施。角度MAE平均悪化、2–5m RMSE全seed悪化、false-Green 8→12で採用非推奨。FP32深度差基準超過0/3、FP16 3/3。実歩行距離・端末速度未評価。

English: All 300 epochs, selected epochs 64/82/79, fixed 1,074-image test and six TFLite evaluations completed; other conditions untested. Angle MAE worsened overall; near-depth RMSE worsened for all seeds, and false-Green predictions increased 8→12 (repeated seed-frame predictions). Do not adopt on this evidence. FP32 depth-drift flags 0/3, FP16 3/3. Walking distance and phone latency untested.

### 予測入口での深度損失 / Depth loss at predicted entrance (2026-12-27)

[Experimental branch](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-27-depth-predicted-entrance-v1). Add 0.5-weight Smooth L1 between depth sampled at differentiable predicted near-side midpoint and median valid sensor depth near annotated entrance; exclude 0.001m missing-value floor from added loss.

| Metric / 指標 (3-seed mean) | main-only | PyTorch | FP32 | FP16 |
|---|---:|---:|---:|---:|
| Point-derived angle MAE (°) ↓ | 13.534 | 23.724 | 23.724 | 23.723 |
| 2–5m RMSE (m) ↓ | 0.745333 | 0.753946 | 0.753972 | 0.754108 |
| Signal macro F1 ↑ | 0.90568 | 0.74873 | 0.74873 | 0.74873 |
| Green precision ↑ | 0.92679 | 0.51918 | 0.51918 | 0.51918 |
| Green recall ↑ | 0.78571 | 0.50794 | 0.50794 | 0.50794 |
| Red→Green (3-seed sum) ↓ | 3 | 32 | 32 | 32 |
| No-Light→Green (3-seed sum) ↓ | 5 | 28 | 28 | 28 |

日本語: GT/raw 300エポック、選定88/100/97、固定1,074枚のテストとFP32/FP16全6評価完了。他条件未実施。角度・信号F1全seed悪化、false-Green 8→60、近距離RMSE平均悪化。入口距離の過大推定低減は直接評価していないため未確認、採用非推奨。FP32深度差基準超過0/3、FP16 3/3（最大画像別p99差0.495m）。実機速度未測定。

English: 300 epochs, validation selection 88/100/97, fixed 1,074-image tests and six TFLite evaluations completed; other conditions untested. Angle and signal F1 deteriorated in every seed; false-Green predictions 8→60 and mean near-depth RMSE worsened. No direct entrance-distance/overestimation evaluation; intended benefit unverified. Do not adopt. FP32 depth-drift flags 0/3, FP16 3/3 (max image-wise p99 discrepancy 0.495m). Handset latency unmeasured.

## 2026-12-27 EfficientNet-B1/B2（GT/raw） / EfficientNet-B1/B2 (GT/raw)

[実験ブランチ / Experiment branch](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-27-encoder-efficientnet-b1-b2-v1)

B0対照からencoderのみ変更し、B1/B2各3 seed×100、計600エポック。GT/rawのみ、独立テスト1,074枚/seed。選定重み・12 TFLiteモデル（FP32/FP16）の全テストとSHA256検証完了。

Only the encoder was replaced relative to B0; both B1/B2 completed three seeds × 100 epochs, 600 total. GT/raw only; 1,074 held-out images per seed. Verified selected checkpoints and all 12 FP32/FP16 TFLite tests and hashes.

| Model | Point-angle MAE (°) | 2–5 m RMSE (m) | Signal macro F1 | Red→Green | No-Light→Green |
|---|---:|---:|---:|---:|---:|
| B0 main-only | 13.534 | 0.74533 | 0.90568 | 3 | 5 |
| B1 PyTorch | 13.872 | 0.75416 | 0.87472 | 3 | 13 |
| B2 PyTorch | 12.900 | 0.73156 | 0.87927 | 5 | 14 |
| B1 FP32 | 13.87167 | 0.75417 | 0.87472 | 3 | 13 |
| B1 FP16 | 13.87631 | 0.75424 | 0.87472 | 3 | 13 |
| B2 FP32 | 12.90035 | 0.73157 | 0.87927 | 5 | 14 |
| B2 FP16 | 12.89729 | 0.73160 | 0.87927 | 5 | 14 |

B2は角度・深度が改善したが信号性能低下、誤Green増加。B1も3指標平均が悪化。FP16は深度許容値超過6/6、FP32は0/6。誤Greenは3 seedの予測合計。端末速度・実歩行距離は未検証。

B2 improved mean angle/depth but worsened signal quality and false-Green errors; B1 worsened all three means. FP16 depth tolerance exceeded for 6/6 vs FP32 0/6. False-Green counts sum predictions across seeds, not unique frames. Device latency and walking-distance accuracy remain unverified.

## 2026-12-27 5段深度デコーダー（GT/raw） / Five-stage depth decoder (GT/raw)

[実験ブランチ / Experiment branch](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-27-depth-five-stage-decoder-v1)

B0を維持しRGB skip付き入力解像度段を追加。GT/raw 3 seed×100エポック、1,074枚/seedの独立テスト。選定重み3個とFP32/FP16全6モデルの評価・SHA256照合済み。

Added a full-resolution RGB-skip decoder stage with B0 unchanged; three seeds × 100 epochs, GT/raw only, 1,074 held-out images per seed. Verified three selected checkpoints and six FP32/FP16 TFLite tests/hashes.

| Model | Point-angle MAE (°) | 2–5 m RMSE (m) | Signal macro F1 | Red→Green | No-Light→Green |
|---|---:|---:|---:|---:|---:|
| main-only | 13.534 | 0.74533 | 0.90568 | 3 | 5 |
| Five-stage PyTorch | 13.658 | 0.74166 | 0.91448 | 3 | 2 |
| Five-stage FP32 | 13.65837 | 0.74168 | 0.91448 | 3 | 2 |
| Five-stage FP16 | 13.66292 | 0.74183 | 0.91448 | 3 | 2 |

深度・信号平均は改善、角度悪化。FP32深度許容値超過0/3、FP16 3/3。誤Greenは3 seedの予測合計。実機速度・入口歩行距離・境界品質は未検証。

Mean depth/signal improved, angle worsened. FP32 depth tolerance exceeded 0/3; FP16 3/3. Counts sum predictions over three seeds. Device latency, walking-distance and boundary quality remain unverified.

### signal-hierarchical-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-28-signal-hierarchical-v1)

Macro F1 0.9057 → 0.8881; angle MAE 13.5340 → 14.0559°; 2–5 m RMSE 0.7453 → 0.7303 m; Green precision 0.9268 → 0.8631, recall 0.7857 → 0.7381; Red→Green 3→5, No-Light→Green 5→10 (total 8→15). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。 初回ONNX変換はLog(Sigmoid)の数値飽和で−infが生じ失敗。変換時だけ数学的に等価な安定log-sigmoidに置換し、未変更のPyTorch出力との照合を実施。許容誤差は緩和していない。

Macro F1 0.9057 → 0.8881; angle MAE 13.5340 → 14.0559°; 2–5 m RMSE 0.7453 → 0.7303 m; Green precision 0.9268 → 0.8631, recall 0.7857 → 0.7381; Red→Green 3→5, No-Light→Green 5→10 (total 8→15). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: No training interruption observed. The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources. Initial ONNX export failed because Log(Sigmoid) saturated to −inf; export-only stable log-sigmoid rewrite, checked against the unmodified PyTorch reference. No thresholds were relaxed.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.7562 | 14.1850 → 14.2937 | 13.8100 → 14.1180 | 13.5340 → 14.0559 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7512 | 0.7519 → 0.7311 | 0.7471 → 0.7087 | 0.7453 → 0.7303 |
| Macro F1 | 0.9039 → 0.8820 | 0.9025 → 0.8907 | 0.9107 → 0.8915 | 0.9057 → 0.8881 |
| No-Light precision | 0.9833 → 0.9802 | 0.9783 → 0.9762 | 0.9783 → 0.9804 | 0.9800 → 0.9789 |
| No-Light recall | 0.9916 → 0.9916 | 0.9968 → 0.9937 | 0.9968 → 0.9968 | 0.9951 → 0.9940 |
| No-Light f1 | 0.9874 → 0.9859 | 0.9875 → 0.9849 | 0.9875 → 0.9885 | 0.9875 → 0.9864 |
| Green precision | 0.9000 → 0.8205 | 0.9375 → 0.8571 | 0.9429 → 0.9118 | 0.9268 → 0.8631 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.7143 | 0.7857 → 0.7381 | 0.7857 → 0.7381 |
| Green f1 | 0.8780 → 0.7901 | 0.8108 → 0.7792 | 0.8571 → 0.8158 | 0.8487 → 0.7950 |
| Red precision | 0.8800 → 0.9178 | 0.9589 → 0.9718 | 0.9571 → 0.9178 | 0.9320 → 0.9358 |
| Red recall | 0.8148 → 0.8272 | 0.8642 → 0.8519 | 0.8272 → 0.8272 | 0.8354 → 0.8354 |
| Red f1 | 0.8462 → 0.8701 | 0.9091 → 0.9079 | 0.8874 → 0.8701 | 0.8809 → 0.8827 |
| Red → Green | 1 → 3 | 1 → 1 | 1 → 1 | 1.00 → 1.67 |
| No-Light → Green | 3 → 4 | 1 → 4 | 1 → 2 | 1.67 → 3.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.0559 | 14.0560 | 14.0453 |
| 2–5 m depth RMSE (m) | 0.7303 | 0.7304 | 0.7303 |
| Macro F1 | 0.8881 | 0.8881 | 0.8872 |
| No-Light precision | 0.9789 | 0.9789 | 0.9786 |
| No-Light recall | 0.9940 | 0.9940 | 0.9940 |
| No-Light f1 | 0.9864 | 0.9864 | 0.9863 |
| Green precision | 0.8631 | 0.8631 | 0.8631 |
| Green recall | 0.7381 | 0.7381 | 0.7381 |
| Green f1 | 0.7950 | 0.7950 | 0.7950 |
| Red precision | 0.9358 | 0.9358 | 0.9354 |
| Red recall | 0.8354 | 0.8354 | 0.8313 |
| Red f1 | 0.8827 | 0.8827 | 0.8803 |
| Red → Green | 1.6667 | 1.6667 | 1.6667 |
| No-Light → Green | 3.3333 | 3.3333 | 3.3333 |
| Red → Green (sum) | 5 | 5 | 5 |
| No-Light → Green (sum) | 10 | 10 | 10 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000622 | 0.123077 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.49 |

### signal-fpn-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-28-signal-fpn-v1)

Macro F1 0.9057 → 0.8949; angle MAE 13.5340 → 14.3888°; 2–5 m RMSE 0.7453 → 0.7213 m; Green precision 0.9268 → 0.8704, recall 0.7857 → 0.7460; Red→Green 3→4, No-Light→Green 5→10 (total 8→14). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。 初回ONNX変換はadaptive average poolingの入力形状が推論できず失敗。変換時のみ64×32の特徴量を確認し、16×16・stride 16の等価な平均poolで4×2を生成。未変更PyTorchとの許容誤差は維持。

Macro F1 0.9057 → 0.8949; angle MAE 13.5340 → 14.3888°; 2–5 m RMSE 0.7453 → 0.7213 m; Green precision 0.9268 → 0.8704, recall 0.7857 → 0.7460; Red→Green 3→4, No-Light→Green 5→10 (total 8→14). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: No training interruption observed. The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources. Initial ONNX export failed because the adaptive average pool input shape was not statically inferred. Export-only fixed 16×16 average pooling (stride 16) at verified 64×32 feature size produces the identical 4×2 pooling; original PyTorch parity thresholds unchanged.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.5757 | 14.1850 → 14.9766 | 13.8100 → 13.6142 | 13.5340 → 14.3888 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7320 | 0.7519 → 0.6873 | 0.7471 → 0.7447 | 0.7453 → 0.7213 |
| Macro F1 | 0.9039 → 0.8899 | 0.9025 → 0.8869 | 0.9107 → 0.9078 | 0.9057 → 0.8949 |
| No-Light precision | 0.9833 → 0.9783 | 0.9783 → 0.9813 | 0.9783 → 0.9803 | 0.9800 → 0.9799 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9926 | 0.9968 → 0.9937 | 0.9951 → 0.9933 |
| No-Light f1 | 0.9874 → 0.9859 | 0.9875 → 0.9869 | 0.9875 → 0.9869 | 0.9875 → 0.9866 |
| Green precision | 0.9000 → 0.8611 | 0.9375 → 0.8333 | 0.9429 → 0.9167 | 0.9268 → 0.8704 |
| Green recall | 0.8571 → 0.7381 | 0.7143 → 0.7143 | 0.7857 → 0.7857 | 0.7857 → 0.7460 |
| Green f1 | 0.8780 → 0.7949 | 0.8108 → 0.7692 | 0.8571 → 0.8462 | 0.8487 → 0.8034 |
| Red precision | 0.8800 → 0.9444 | 0.9589 → 0.9342 | 0.9571 → 0.9324 | 0.9320 → 0.9370 |
| Red recall | 0.8148 → 0.8395 | 0.8642 → 0.8765 | 0.8272 → 0.8519 | 0.8354 → 0.8560 |
| Red f1 | 0.8462 → 0.8889 | 0.9091 → 0.9045 | 0.8874 → 0.8903 | 0.8809 → 0.8946 |
| Red → Green | 1 → 2 | 1 → 1 | 1 → 1 | 1.00 → 1.33 |
| No-Light → Green | 3 → 3 | 1 → 5 | 1 → 2 | 1.67 → 3.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.3888 | 14.3888 | 14.3995 |
| 2–5 m depth RMSE (m) | 0.7213 | 0.7213 | 0.7216 |
| Macro F1 | 0.8949 | 0.8949 | 0.8949 |
| No-Light precision | 0.9799 | 0.9799 | 0.9799 |
| No-Light recall | 0.9933 | 0.9933 | 0.9933 |
| No-Light f1 | 0.9866 | 0.9866 | 0.9866 |
| Green precision | 0.8704 | 0.8704 | 0.8704 |
| Green recall | 0.7460 | 0.7460 | 0.7460 |
| Green f1 | 0.8034 | 0.8034 | 0.8034 |
| Red precision | 0.9370 | 0.9370 | 0.9370 |
| Red recall | 0.8560 | 0.8560 | 0.8560 |
| Red f1 | 0.8946 | 0.8946 | 0.8946 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 3.3333 | 3.3333 | 3.3333 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 10 | 10 | 10 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001190 | 0.333923 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 23.62 | 11.88 |

### signal-spatial-attention-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-28-signal-spatial-attention-v1)

Macro F1 0.9057 → 0.7211; angle MAE 13.5340 → 14.4206°; 2–5 m RMSE 0.7453 → 0.7283 m; Green precision 0.9268 → 0.5630, recall 0.7857 → 0.3651; Red→Green 3→3, No-Light→Green 5→17 (total 8→20). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

Macro F1 0.9057 → 0.7211; angle MAE 13.5340 → 14.4206°; 2–5 m RMSE 0.7453 → 0.7283 m; Green precision 0.9268 → 0.5630, recall 0.7857 → 0.3651; Red→Green 3→3, No-Light→Green 5→17 (total 8→20). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: No training interruption observed. The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.0640 | 14.1850 → 14.7503 | 13.8100 → 15.4475 | 13.5340 → 14.4206 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7302 | 0.7519 → 0.7213 | 0.7471 → 0.7334 | 0.7453 → 0.7283 |
| Macro F1 | 0.9039 → 0.8877 | 0.9025 → 0.7149 | 0.9107 → 0.5607 | 0.9057 → 0.7211 |
| No-Light precision | 0.9833 → 0.9731 | 0.9783 → 0.9543 | 0.9783 → 0.9516 | 0.9800 → 0.9597 |
| No-Light recall | 0.9916 → 0.9905 | 0.9968 → 0.9884 | 0.9968 → 0.9716 | 0.9951 → 0.9835 |
| No-Light f1 | 0.9874 → 0.9818 | 0.9875 → 0.9711 | 0.9875 → 0.9615 | 0.9875 → 0.9714 |
| Green precision | 0.9000 → 0.8889 | 0.9375 → 0.6000 | 0.9429 → 0.2000 | 0.9268 → 0.5630 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.2857 | 0.7857 → 0.0476 | 0.7857 → 0.3651 |
| Green f1 | 0.8780 → 0.8205 | 0.8108 → 0.3871 | 0.8571 → 0.0769 | 0.8487 → 0.4282 |
| Red precision | 0.8800 → 0.9286 | 0.9589 → 0.8551 | 0.9571 → 0.6022 | 0.9320 → 0.7953 |
| Red recall | 0.8148 → 0.8025 | 0.8642 → 0.7284 | 0.8272 → 0.6914 | 0.8354 → 0.7407 |
| Red f1 | 0.8462 → 0.8609 | 0.9091 → 0.7867 | 0.8874 → 0.6437 | 0.8809 → 0.7638 |
| Red → Green | 1 → 0 | 1 → 1 | 1 → 2 | 1.00 → 1.00 |
| No-Light → Green | 3 → 4 | 1 → 7 | 1 → 6 | 1.67 → 5.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.4206 | 14.4206 | 14.4382 |
| 2–5 m depth RMSE (m) | 0.7283 | 0.7283 | 0.7282 |
| Macro F1 | 0.7211 | 0.7211 | 0.7211 |
| No-Light precision | 0.9597 | 0.9597 | 0.9597 |
| No-Light recall | 0.9835 | 0.9835 | 0.9835 |
| No-Light f1 | 0.9714 | 0.9714 | 0.9714 |
| Green precision | 0.5630 | 0.5630 | 0.5630 |
| Green recall | 0.3651 | 0.3651 | 0.3651 |
| Green f1 | 0.4282 | 0.4282 | 0.4282 |
| Red precision | 0.7953 | 0.7953 | 0.7953 |
| Red recall | 0.7407 | 0.7407 | 0.7407 |
| Red f1 | 0.7638 | 0.7638 | 0.7638 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 5.6667 | 5.6667 | 5.6667 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 17 | 17 | 17 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000711 | 0.336482 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.91 | 11.52 |

### signal-hard-negative-mining-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-28-signal-hard-negative-mining-v1)

Macro F1 0.9057 → 0.9143; angle MAE 13.5340 → 13.8987°; 2–5 m RMSE 0.7453 → 0.7337 m; Green precision 0.9268 → 0.9518, recall 0.7857 → 0.7540; Red→Green 3→1, No-Light→Green 5→4 (total 8→5). 信号F1は改善、誤Green総数は減少。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

Macro F1 0.9057 → 0.9143; angle MAE 13.5340 → 13.8987°; 2–5 m RMSE 0.7453 → 0.7337 m; Green precision 0.9268 → 0.9518, recall 0.7857 → 0.7540; Red→Green 3→1, No-Light→Green 5→4 (total 8→5). Macro F1 improved, angle MAE worsened, depth improved. False-Green total improved; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: No training interruption observed. The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.5491 | 14.1850 → 14.1817 | 13.8100 → 13.9652 | 13.5340 → 13.8987 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7380 | 0.7519 → 0.7268 | 0.7471 → 0.7362 | 0.7453 → 0.7337 |
| Macro F1 | 0.9039 → 0.9200 | 0.9025 → 0.9208 | 0.9107 → 0.9022 | 0.9057 → 0.9143 |
| No-Light precision | 0.9833 → 0.9834 | 0.9783 → 0.9784 | 0.9783 → 0.9813 | 0.9800 → 0.9810 |
| No-Light recall | 0.9916 → 0.9947 | 0.9968 → 0.9979 | 0.9968 → 0.9937 | 0.9951 → 0.9954 |
| No-Light f1 | 0.9874 → 0.9890 | 0.9875 → 0.9880 | 0.9875 → 0.9875 | 0.9875 → 0.9882 |
| Green precision | 0.9000 → 0.9189 | 0.9375 → 0.9697 | 0.9429 → 0.9667 | 0.9268 → 0.9518 |
| Green recall | 0.8571 → 0.8095 | 0.7143 → 0.7619 | 0.7857 → 0.6905 | 0.7857 → 0.7540 |
| Green f1 | 0.8780 → 0.8608 | 0.8108 → 0.8533 | 0.8571 → 0.8056 | 0.8487 → 0.8399 |
| Red precision | 0.8800 → 0.9467 | 0.9589 → 0.9859 | 0.9571 → 0.9136 | 0.9320 → 0.9487 |
| Red recall | 0.8148 → 0.8765 | 0.8642 → 0.8642 | 0.8272 → 0.9136 | 0.8354 → 0.8848 |
| Red f1 | 0.8462 → 0.9103 | 0.9091 → 0.9211 | 0.8874 → 0.9136 | 0.8809 → 0.9150 |
| Red → Green | 1 → 1 | 1 → 0 | 1 → 0 | 1.00 → 0.33 |
| No-Light → Green | 3 → 2 | 1 → 1 | 1 → 1 | 1.67 → 1.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.8987 | 13.8987 | 13.8974 |
| 2–5 m depth RMSE (m) | 0.7337 | 0.7337 | 0.7337 |
| Macro F1 | 0.9143 | 0.9143 | 0.9143 |
| No-Light precision | 0.9810 | 0.9810 | 0.9810 |
| No-Light recall | 0.9954 | 0.9954 | 0.9954 |
| No-Light f1 | 0.9882 | 0.9882 | 0.9882 |
| Green precision | 0.9518 | 0.9518 | 0.9518 |
| Green recall | 0.7540 | 0.7540 | 0.7540 |
| Green f1 | 0.8399 | 0.8399 | 0.8399 |
| Red precision | 0.9487 | 0.9487 | 0.9487 |
| Red recall | 0.8848 | 0.8848 | 0.8848 |
| Red f1 | 0.9150 | 0.9150 | 0.9150 |
| Red → Green | 0.3333 | 0.3333 | 0.3333 |
| No-Light → Green | 1.3333 | 1.3333 | 1.3333 |
| Red → Green (sum) | 1 | 1 | 1 |
| No-Light → Green (sum) | 4 | 4 | 4 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001003 | 0.174049 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### signal-imvisible-pretraining-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-28-signal-imvisible-pretraining-v1)

ImVisibleのレビュー済み訓練分割のみ（3,653枚：Red 853、Green 1,332、No-Light 1,468）。各seed15エポック（計45）とソース・重みのSHA256を確認。encoder、キーポイント・物体性にも共有されるhead_feat、light_headを転移し、キーポイント・物体性の出力層は直接事前学習していない。外部の検証・test画像は事前学習・重み選択に用いず、元の訓練分割と検証分割で本学習・重み選択を実施。

Macro F1 0.9057 → 0.9098; angle MAE 13.5340 → 14.2291°; 2–5 m RMSE 0.7453 → 0.7674 m; Green precision 0.9268 → 0.9203, recall 0.7857 → 0.8175; Red→Green 3→4, No-Light→Green 5→5 (total 8→9). 信号F1は改善、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。 初回TFLite評価は実験名の接頭辞により不要なImVisible外部testを有効化し、対応するPyTorch外部評価CSVがないため集計に失敗。途中の4件の出力は保存し、対象フィルタ修正・別キャッシュで全6モデルを指定の固定testのみ再評価した。外部test結果は学習・重み選択・報告比較に使用していない。

ImVisible reviewed training split only (3,653 images: Red 853, Green 1,332, No-Light 1,468); all 15 epochs per seed (45 total), source and checkpoint SHA256 verified. The encoder, shared head_feat projection (also used by the keypoint and objectness heads), and light_head were transferred; their keypoint/objectness output layers were not directly pretrained. No external validation/test images were used for pretraining or weight selection. Final training used the original train split and selection the original validation split.

Macro F1 0.9057 → 0.9098; angle MAE 13.5340 → 14.2291°; 2–5 m RMSE 0.7453 → 0.7674 m; Green precision 0.9268 → 0.9203, recall 0.7857 → 0.8175; Red→Green 3→4, No-Light→Green 5→5 (total 8→9). Macro F1 improved, angle MAE worsened, depth worsened. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: No training interruption observed. The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources. The initial TFLite evaluator incorrectly enabled the external ImVisible test by run-name prefix, then failed to aggregate because no paired external PyTorch test CSV existed. The four partial evaluation outputs were preserved; all six exports were reevaluated on the requested final test only with a separate cache and corrected run filter. External test results were not used for training, model selection, or reported comparisons.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.5969 | 14.1850 → 14.1798 | 13.8100 → 13.9107 | 13.5340 → 14.2291 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7531 | 0.7519 → 0.7588 | 0.7471 → 0.7902 | 0.7453 → 0.7674 |
| Macro F1 | 0.9039 → 0.9186 | 0.9025 → 0.9062 | 0.9107 → 0.9046 | 0.9057 → 0.9098 |
| No-Light precision | 0.9833 → 0.9834 | 0.9783 → 0.9763 | 0.9783 → 0.9743 | 0.9800 → 0.9780 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9947 | 0.9968 → 0.9958 | 0.9951 → 0.9947 |
| No-Light f1 | 0.9874 → 0.9885 | 0.9875 → 0.9854 | 0.9875 → 0.9849 | 0.9875 → 0.9863 |
| Green precision | 0.9000 → 0.8974 | 0.9375 → 0.9189 | 0.9429 → 0.9444 | 0.9268 → 0.9203 |
| Green recall | 0.8571 → 0.8333 | 0.7143 → 0.8095 | 0.7857 → 0.8095 | 0.7857 → 0.8175 |
| Green f1 | 0.8780 → 0.8642 | 0.8108 → 0.8608 | 0.8571 → 0.8718 | 0.8487 → 0.8656 |
| Red precision | 0.8800 → 0.9459 | 0.9589 → 0.9559 | 0.9571 → 0.9545 | 0.9320 → 0.9521 |
| Red recall | 0.8148 → 0.8642 | 0.8642 → 0.8025 | 0.8272 → 0.7778 | 0.8354 → 0.8148 |
| Red f1 | 0.8462 → 0.9032 | 0.9091 → 0.8725 | 0.8874 → 0.8571 | 0.8809 → 0.8776 |
| Red → Green | 1 → 2 | 1 → 1 | 1 → 1 | 1.00 → 1.33 |
| No-Light → Green | 3 → 2 | 1 → 2 | 1 → 1 | 1.67 → 1.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.2291 | 14.2291 | 14.2410 |
| 2–5 m depth RMSE (m) | 0.7674 | 0.7674 | 0.7675 |
| Macro F1 | 0.9098 | 0.9098 | 0.9105 |
| No-Light precision | 0.9780 | 0.9780 | 0.9780 |
| No-Light recall | 0.9947 | 0.9947 | 0.9951 |
| No-Light f1 | 0.9863 | 0.9863 | 0.9865 |
| Green precision | 0.9203 | 0.9203 | 0.9203 |
| Green recall | 0.8175 | 0.8175 | 0.8175 |
| Green f1 | 0.8656 | 0.8656 | 0.8656 |
| Red precision | 0.9521 | 0.9521 | 0.9564 |
| Red recall | 0.8148 | 0.8148 | 0.8148 |
| Red f1 | 0.8776 | 0.8776 | 0.8796 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 1.6667 | 1.6667 | 1.6667 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 5 | 5 | 5 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000771 | 0.171348 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### signal-saturation-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-29-signal-saturation-v1)

色処理条件：固定彩度1.25倍。TFLiteは同じ固定補正（リサイズ・色変換・1回のみ正規化）を施したRGB float32入力が必要であり、補正処理はモデル内に含まれない。Macro F1 0.9057 → 0.8924; angle MAE 13.5340 → 13.6458°; 2–5 m RMSE 0.7453 → 0.7398 m; Green precision 0.9268 → 0.8956, recall 0.7857 → 0.7460; Red→Green 3→4, No-Light→Green 5→7 (total 8→11). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

Color profile: fixed saturation ×1.25. TFLite expects RGB float32 after the same fixed preprocessing (resize, color transform, normalize once); the transform is not embedded in the model. Macro F1 0.9057 → 0.8924; angle MAE 13.5340 → 13.6458°; 2–5 m RMSE 0.7453 → 0.7398 m; Green precision 0.9268 → 0.8956, recall 0.7857 → 0.7460; Red→Green 3→4, No-Light→Green 5→7 (total 8→11). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.8541 | 14.1850 → 12.8154 | 13.8100 → 14.2680 | 13.5340 → 13.6458 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7451 | 0.7519 → 0.7373 | 0.7471 → 0.7371 | 0.7453 → 0.7398 |
| Macro F1 | 0.9039 → 0.8865 | 0.9025 → 0.8874 | 0.9107 → 0.9033 | 0.9057 → 0.8924 |
| No-Light precision | 0.9833 → 0.9753 | 0.9783 → 0.9772 | 0.9783 → 0.9803 | 0.9800 → 0.9776 |
| No-Light recall | 0.9916 → 0.9958 | 0.9968 → 0.9916 | 0.9968 → 0.9958 | 0.9951 → 0.9944 |
| No-Light f1 | 0.9874 → 0.9854 | 0.9875 → 0.9843 | 0.9875 → 0.9880 | 0.9875 → 0.9859 |
| Green precision | 0.9000 → 0.9091 | 0.9375 → 0.8611 | 0.9429 → 0.9167 | 0.9268 → 0.8956 |
| Green recall | 0.8571 → 0.7143 | 0.7143 → 0.7381 | 0.7857 → 0.7857 | 0.7857 → 0.7460 |
| Green f1 | 0.8780 → 0.8000 | 0.8108 → 0.7949 | 0.8571 → 0.8462 | 0.8487 → 0.8137 |
| Red precision | 0.8800 → 0.9429 | 0.9589 → 0.9315 | 0.9571 → 0.9306 | 0.9320 → 0.9350 |
| Red recall | 0.8148 → 0.8148 | 0.8642 → 0.8395 | 0.8272 → 0.8272 | 0.8354 → 0.8272 |
| Red f1 | 0.8462 → 0.8742 | 0.9091 → 0.8831 | 0.8874 → 0.8758 | 0.8809 → 0.8777 |
| Red → Green | 1 → 1 | 1 → 1 | 1 → 2 | 1.00 → 1.33 |
| No-Light → Green | 3 → 2 | 1 → 4 | 1 → 1 | 1.67 → 2.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.6458 | 13.6458 | 13.6379 |
| 2–5 m depth RMSE (m) | 0.7398 | 0.7399 | 0.7399 |
| Macro F1 | 0.8924 | 0.8924 | 0.8924 |
| No-Light precision | 0.9776 | 0.9776 | 0.9776 |
| No-Light recall | 0.9944 | 0.9944 | 0.9944 |
| No-Light f1 | 0.9859 | 0.9859 | 0.9859 |
| Green precision | 0.8956 | 0.8956 | 0.8956 |
| Green recall | 0.7460 | 0.7460 | 0.7460 |
| Green f1 | 0.8137 | 0.8137 | 0.8137 |
| Red precision | 0.9350 | 0.9350 | 0.9350 |
| Red recall | 0.8272 | 0.8272 | 0.8272 |
| Red f1 | 0.8777 | 0.8777 | 0.8777 |
| Red → Green | 1.3333 | 1.3333 | 1.3333 |
| No-Light → Green | 2.3333 | 2.3333 | 2.3333 |
| Red → Green (sum) | 4 | 4 | 4 |
| No-Light → Green (sum) | 7 | 7 | 7 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000683 | 0.138413 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### signal-clahe-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-29-signal-clahe-v1)

色処理条件：固定Lab LチャネルCLAHE、clip limit 2、8×8格子。TFLiteは同じ固定補正（リサイズ・色変換・1回のみ正規化）を施したRGB float32入力が必要であり、補正処理はモデル内に含まれない。Macro F1 0.9057 → 0.8830; angle MAE 13.5340 → 14.3124°; 2–5 m RMSE 0.7453 → 0.7400 m; Green precision 0.9268 → 0.8820, recall 0.7857 → 0.7540; Red→Green 3→3, No-Light→Green 5→10 (total 8→13). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

Color profile: fixed Lab L-channel CLAHE, clip limit 2, 8×8 grid. TFLite expects RGB float32 after the same fixed preprocessing (resize, color transform, normalize once); the transform is not embedded in the model. Macro F1 0.9057 → 0.8830; angle MAE 13.5340 → 14.3124°; 2–5 m RMSE 0.7453 → 0.7400 m; Green precision 0.9268 → 0.8820, recall 0.7857 → 0.7540; Red→Green 3→3, No-Light→Green 5→10 (total 8→13). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.9063 | 14.1850 → 15.3290 | 13.8100 → 13.7018 | 13.5340 → 14.3124 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7701 | 0.7519 → 0.7217 | 0.7471 → 0.7283 | 0.7453 → 0.7400 |
| Macro F1 | 0.9039 → 0.8779 | 0.9025 → 0.8758 | 0.9107 → 0.8952 | 0.9057 → 0.8830 |
| No-Light precision | 0.9833 → 0.9762 | 0.9783 → 0.9722 | 0.9783 → 0.9783 | 0.9800 → 0.9756 |
| No-Light recall | 0.9916 → 0.9926 | 0.9968 → 0.9916 | 0.9968 → 0.9947 | 0.9951 → 0.9930 |
| No-Light f1 | 0.9874 → 0.9844 | 0.9875 → 0.9818 | 0.9875 → 0.9864 | 0.9875 → 0.9842 |
| Green precision | 0.9000 → 0.8889 | 0.9375 → 0.8158 | 0.9429 → 0.9412 | 0.9268 → 0.8820 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.7381 | 0.7857 → 0.7619 | 0.7857 → 0.7540 |
| Green f1 | 0.8780 → 0.8205 | 0.8108 → 0.7750 | 0.8571 → 0.8421 | 0.8487 → 0.8125 |
| Red precision | 0.8800 → 0.8873 | 0.9589 → 0.9697 | 0.9571 → 0.9041 | 0.9320 → 0.9204 |
| Red recall | 0.8148 → 0.7778 | 0.8642 → 0.7901 | 0.8272 → 0.8148 | 0.8354 → 0.7942 |
| Red f1 | 0.8462 → 0.8289 | 0.9091 → 0.8707 | 0.8874 → 0.8571 | 0.8809 → 0.8523 |
| Red → Green | 1 → 1 | 1 → 1 | 1 → 1 | 1.00 → 1.00 |
| No-Light → Green | 3 → 3 | 1 → 6 | 1 → 1 | 1.67 → 3.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.3124 | 14.3124 | 14.3171 |
| 2–5 m depth RMSE (m) | 0.7400 | 0.7400 | 0.7401 |
| Macro F1 | 0.8830 | 0.8830 | 0.8815 |
| No-Light precision | 0.9756 | 0.9756 | 0.9752 |
| No-Light recall | 0.9930 | 0.9930 | 0.9930 |
| No-Light f1 | 0.9842 | 0.9842 | 0.9840 |
| Green precision | 0.8820 | 0.8820 | 0.8730 |
| Green recall | 0.7540 | 0.7540 | 0.7540 |
| Green f1 | 0.8125 | 0.8125 | 0.8089 |
| Red precision | 0.9204 | 0.9204 | 0.9242 |
| Red recall | 0.7942 | 0.7942 | 0.7901 |
| Red f1 | 0.8523 | 0.8523 | 0.8517 |
| Red → Green | 1.0000 | 1.0000 | 1.3333 |
| No-Light → Green | 3.3333 | 3.3333 | 3.3333 |
| Red → Green (sum) | 3 | 3 | 4 |
| No-Light → Green (sum) | 10 | 10 | 10 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000731 | 0.273254 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### signal-color-difference-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-29-signal-color-difference-v1)

色処理条件：固定赤–シアン差の補正、delta 0.15。TFLiteは同じ固定補正（リサイズ・色変換・1回のみ正規化）を施したRGB float32入力が必要であり、補正処理はモデル内に含まれない。Macro F1 0.9057 → 0.8881; angle MAE 13.5340 → 14.0666°; 2–5 m RMSE 0.7453 → 0.7226 m; Green precision 0.9268 → 0.8826, recall 0.7857 → 0.7302; Red→Green 3→3, No-Light→Green 5→9 (total 8→12). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

Color profile: fixed red–cyan difference adjustment, delta 0.15. TFLite expects RGB float32 after the same fixed preprocessing (resize, color transform, normalize once); the transform is not embedded in the model. Macro F1 0.9057 → 0.8881; angle MAE 13.5340 → 14.0666°; 2–5 m RMSE 0.7453 → 0.7226 m; Green precision 0.9268 → 0.8826, recall 0.7857 → 0.7302; Red→Green 3→3, No-Light→Green 5→9 (total 8→12). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.5862 | 14.1850 → 14.4025 | 13.8100 → 14.2110 | 13.5340 → 14.0666 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7294 | 0.7519 → 0.7188 | 0.7471 → 0.7196 | 0.7453 → 0.7226 |
| Macro F1 | 0.9039 → 0.9183 | 0.9025 → 0.8598 | 0.9107 → 0.8863 | 0.9057 → 0.8881 |
| No-Light precision | 0.9833 → 0.9823 | 0.9783 → 0.9742 | 0.9783 → 0.9793 | 0.9800 → 0.9786 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9937 | 0.9968 → 0.9947 | 0.9951 → 0.9940 |
| No-Light f1 | 0.9874 → 0.9880 | 0.9875 → 0.9839 | 0.9875 → 0.9870 | 0.9875 → 0.9863 |
| Green precision | 0.9000 → 0.9000 | 0.9375 → 0.8387 | 0.9429 → 0.9091 | 0.9268 → 0.8826 |
| Green recall | 0.8571 → 0.8571 | 0.7143 → 0.6190 | 0.7857 → 0.7143 | 0.7857 → 0.7302 |
| Green f1 | 0.8780 → 0.8780 | 0.8108 → 0.7123 | 0.8571 → 0.8000 | 0.8487 → 0.7968 |
| Red precision | 0.8800 → 0.9444 | 0.9589 → 0.9315 | 0.9571 → 0.9067 | 0.9320 → 0.9275 |
| Red recall | 0.8148 → 0.8395 | 0.8642 → 0.8395 | 0.8272 → 0.8395 | 0.8354 → 0.8395 |
| Red f1 | 0.8462 → 0.8889 | 0.9091 → 0.8831 | 0.8874 → 0.8718 | 0.8809 → 0.8813 |
| Red → Green | 1 → 1 | 1 → 1 | 1 → 1 | 1.00 → 1.00 |
| No-Light → Green | 3 → 3 | 1 → 4 | 1 → 2 | 1.67 → 3.00 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.0666 | 14.0666 | 14.0592 |
| 2–5 m depth RMSE (m) | 0.7226 | 0.7226 | 0.7226 |
| Macro F1 | 0.8881 | 0.8881 | 0.8893 |
| No-Light precision | 0.9786 | 0.9786 | 0.9786 |
| No-Light recall | 0.9940 | 0.9940 | 0.9944 |
| No-Light f1 | 0.9863 | 0.9863 | 0.9864 |
| Green precision | 0.8826 | 0.8826 | 0.8919 |
| Green recall | 0.7302 | 0.7302 | 0.7302 |
| Green f1 | 0.7968 | 0.7968 | 0.8001 |
| Red precision | 0.9275 | 0.9275 | 0.9275 |
| Red recall | 0.8395 | 0.8395 | 0.8395 |
| Red f1 | 0.8813 | 0.8813 | 0.8813 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 3.0000 | 3.0000 | 2.6667 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 9 | 9 | 8 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001072 | 0.104963 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### signal-gamma-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-29-signal-gamma-v1)

色処理条件：固定ガンマ1.2。TFLiteは同じ固定補正（リサイズ・色変換・1回のみ正規化）を施したRGB float32入力が必要であり、補正処理はモデル内に含まれない。Macro F1 0.9057 → 0.8775; angle MAE 13.5340 → 13.7440°; 2–5 m RMSE 0.7453 → 0.7378 m; Green precision 0.9268 → 0.8378, recall 0.7857 → 0.7381; Red→Green 3→5, No-Light→Green 5→13 (total 8→18). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

Color profile: fixed gamma 1.2. TFLite expects RGB float32 after the same fixed preprocessing (resize, color transform, normalize once); the transform is not embedded in the model. Macro F1 0.9057 → 0.8775; angle MAE 13.5340 → 13.7440°; 2–5 m RMSE 0.7453 → 0.7378 m; Green precision 0.9268 → 0.8378, recall 0.7857 → 0.7381; Red→Green 3→5, No-Light→Green 5→13 (total 8→18). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.2615 | 14.1850 → 13.5149 | 13.8100 → 14.4555 | 13.5340 → 13.7440 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7530 | 0.7519 → 0.7750 | 0.7471 → 0.6854 | 0.7453 → 0.7378 |
| Macro F1 | 0.9039 → 0.8953 | 0.9025 → 0.8575 | 0.9107 → 0.8796 | 0.9057 → 0.8775 |
| No-Light precision | 0.9833 → 0.9833 | 0.9783 → 0.9712 | 0.9783 → 0.9753 | 0.9800 → 0.9766 |
| No-Light recall | 0.9916 → 0.9916 | 0.9968 → 0.9916 | 0.9968 → 0.9947 | 0.9951 → 0.9926 |
| No-Light f1 | 0.9874 → 0.9874 | 0.9875 → 0.9813 | 0.9875 → 0.9849 | 0.9875 → 0.9845 |
| Green precision | 0.9000 → 0.8684 | 0.9375 → 0.7838 | 0.9429 → 0.8611 | 0.9268 → 0.8378 |
| Green recall | 0.8571 → 0.7857 | 0.7143 → 0.6905 | 0.7857 → 0.7381 | 0.7857 → 0.7381 |
| Green f1 | 0.8780 → 0.8250 | 0.8108 → 0.7342 | 0.8571 → 0.7949 | 0.8487 → 0.7847 |
| Red precision | 0.8800 → 0.8961 | 0.9589 → 0.9545 | 0.9571 → 0.9412 | 0.9320 → 0.9306 |
| Red recall | 0.8148 → 0.8519 | 0.8642 → 0.7778 | 0.8272 → 0.7901 | 0.8354 → 0.8066 |
| Red f1 | 0.8462 → 0.8734 | 0.9091 → 0.8571 | 0.8874 → 0.8591 | 0.8809 → 0.8632 |
| Red → Green | 1 → 1 | 1 → 1 | 1 → 3 | 1.00 → 1.67 |
| No-Light → Green | 3 → 4 | 1 → 7 | 1 → 2 | 1.67 → 4.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.7440 | 13.7440 | 13.7574 |
| 2–5 m depth RMSE (m) | 0.7378 | 0.7378 | 0.7377 |
| Macro F1 | 0.8775 | 0.8775 | 0.8775 |
| No-Light precision | 0.9766 | 0.9766 | 0.9766 |
| No-Light recall | 0.9926 | 0.9926 | 0.9926 |
| No-Light f1 | 0.9845 | 0.9845 | 0.9845 |
| Green precision | 0.8378 | 0.8378 | 0.8378 |
| Green recall | 0.7381 | 0.7381 | 0.7381 |
| Green f1 | 0.7847 | 0.7847 | 0.7847 |
| Red precision | 0.9306 | 0.9306 | 0.9306 |
| Red recall | 0.8066 | 0.8066 | 0.8066 |
| Red f1 | 0.8632 | 0.8632 | 0.8632 |
| Red → Green | 1.6667 | 1.6667 | 1.6667 |
| No-Light → Green | 4.3333 | 4.3333 | 4.3333 |
| Red → Green (sum) | 5 | 5 | 5 |
| No-Light → Green (sum) | 13 | 13 | 13 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000788 | 0.235411 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### signal-exposure-saturation-augmentation-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-29-signal-exposure-saturation-augmentation-v1)

色処理条件：学習時のみガンマ0.8–1.25、彩度0.7–1.3。ランダム補正は学習時のみ適用し、検証・テスト・変換後推論では通常のRGB前処理を使う。Macro F1 0.9057 → 0.8921; angle MAE 13.5340 → 14.7528°; 2–5 m RMSE 0.7453 → 0.7415 m; Green precision 0.9268 → 0.9012, recall 0.7857 → 0.7698; Red→Green 3→3, No-Light→Green 5→8 (total 8→11). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

Color profile: training-only gamma 0.8–1.25 and saturation 0.7–1.3. Random augmentation is training-only; validation, test and exported inference use ordinary RGB preprocessing. Macro F1 0.9057 → 0.8921; angle MAE 13.5340 → 14.7528°; 2–5 m RMSE 0.7453 → 0.7415 m; Green precision 0.9268 → 0.9012, recall 0.7857 → 0.7698; Red→Green 3→3, No-Light→Green 5→8 (total 8→11). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 15.2687 | 14.1850 → 14.5154 | 13.8100 → 14.4742 | 13.5340 → 14.7528 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7738 | 0.7519 → 0.7230 | 0.7471 → 0.7276 | 0.7453 → 0.7415 |
| Macro F1 | 0.9039 → 0.9011 | 0.9025 → 0.8876 | 0.9107 → 0.8876 | 0.9057 → 0.8921 |
| No-Light precision | 0.9833 → 0.9772 | 0.9783 → 0.9803 | 0.9783 → 0.9854 | 0.9800 → 0.9810 |
| No-Light recall | 0.9916 → 0.9937 | 0.9968 → 0.9937 | 0.9968 → 0.9905 | 0.9951 → 0.9926 |
| No-Light f1 | 0.9874 → 0.9854 | 0.9875 → 0.9869 | 0.9875 → 0.9879 | 0.9875 → 0.9868 |
| Green precision | 0.9000 → 0.9697 | 0.9375 → 0.8421 | 0.9429 → 0.8919 | 0.9268 → 0.9012 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.7619 | 0.7857 → 0.7857 | 0.7857 → 0.7698 |
| Green f1 | 0.8780 → 0.8533 | 0.8108 → 0.8000 | 0.8571 → 0.8354 | 0.8487 → 0.8296 |
| Red precision | 0.8800 → 0.9054 | 0.9589 → 0.9306 | 0.9571 → 0.8395 | 0.9320 → 0.8918 |
| Red recall | 0.8148 → 0.8272 | 0.8642 → 0.8272 | 0.8272 → 0.8395 | 0.8354 → 0.8313 |
| Red f1 | 0.8462 → 0.8645 | 0.9091 → 0.8758 | 0.8874 → 0.8395 | 0.8809 → 0.8599 |
| Red → Green | 1 → 0 | 1 → 2 | 1 → 1 | 1.00 → 1.00 |
| No-Light → Green | 3 → 1 | 1 → 4 | 1 → 3 | 1.67 → 2.67 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.7528 | 14.7528 | 14.7801 |
| 2–5 m depth RMSE (m) | 0.7415 | 0.7415 | 0.7415 |
| Macro F1 | 0.8921 | 0.8921 | 0.8921 |
| No-Light precision | 0.9810 | 0.9810 | 0.9810 |
| No-Light recall | 0.9926 | 0.9926 | 0.9926 |
| No-Light f1 | 0.9868 | 0.9868 | 0.9868 |
| Green precision | 0.9012 | 0.9012 | 0.9012 |
| Green recall | 0.7698 | 0.7698 | 0.7698 |
| Green f1 | 0.8296 | 0.8296 | 0.8296 |
| Red precision | 0.8918 | 0.8918 | 0.8918 |
| Red recall | 0.8313 | 0.8313 | 0.8313 |
| Red f1 | 0.8599 | 0.8599 | 0.8599 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 2.6667 | 2.6667 | 2.6667 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 8 | 8 | 8 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000872 | 0.756196 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### signal-white-balance-augmentation-v1 — GT/raw

[Branch / 詳細なseed別結果](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-29-signal-white-balance-augmentation-v1)

色処理条件：学習時のみRGBゲイン0.9–1.1。ランダム補正は学習時のみ適用し、検証・テスト・変換後推論では通常のRGB前処理を使う。Macro F1 0.9057 → 0.8854; angle MAE 13.5340 → 14.1199°; 2–5 m RMSE 0.7453 → 0.7398 m; Green precision 0.9268 → 0.9157, recall 0.7857 → 0.7619; Red→Green 3→5, No-Light→Green 5→4 (total 8→9). 信号F1は悪化、誤Green総数は増加。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習の中断は確認されなかった。固定test後の比較集計でlight_cmがlistであるため型エラーが発生し、保存済みCSVを独立集計して復旧した。学習ソース・重みの変更や再学習なし。

Color profile: training-only RGB gains 0.9–1.1. Random augmentation is training-only; validation, test and exported inference use ordinary RGB preprocessing. Macro F1 0.9057 → 0.8854; angle MAE 13.5340 → 14.1199°; 2–5 m RMSE 0.7453 → 0.7398 m; Green precision 0.9268 → 0.9157, recall 0.7857 → 0.7619; Red→Green 3→5, No-Light→Green 5→4 (total 8→9). Macro F1 worsened, angle MAE worsened, depth improved. False-Green total worsened; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The comparison script failed after fixed-test evaluation because light_cm was already a list; comparison was reconstructed from validated saved CSVs without retraining or modifying the training sources.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.3847 | 14.1850 → 13.6917 | 13.8100 → 15.2834 | 13.5340 → 14.1199 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7233 | 0.7519 → 0.7428 | 0.7471 → 0.7532 | 0.7453 → 0.7398 |
| Macro F1 | 0.9039 → 0.8741 | 0.9025 → 0.8887 | 0.9107 → 0.8933 | 0.9057 → 0.8854 |
| No-Light precision | 0.9833 → 0.9722 | 0.9783 → 0.9753 | 0.9783 → 0.9743 | 0.9800 → 0.9739 |
| No-Light recall | 0.9916 → 0.9926 | 0.9968 → 0.9968 | 0.9968 → 0.9958 | 0.9951 → 0.9951 |
| No-Light f1 | 0.9874 → 0.9823 | 0.9875 → 0.9860 | 0.9875 → 0.9849 | 0.9875 → 0.9844 |
| Green precision | 0.9000 → 0.8649 | 0.9375 → 0.9394 | 0.9429 → 0.9429 | 0.9268 → 0.9157 |
| Green recall | 0.8571 → 0.7619 | 0.7143 → 0.7381 | 0.7857 → 0.7857 | 0.7857 → 0.7619 |
| Green f1 | 0.8780 → 0.8101 | 0.8108 → 0.8267 | 0.8571 → 0.8571 | 0.8487 → 0.8313 |
| Red precision | 0.8800 → 0.9242 | 0.9589 → 0.9275 | 0.9571 → 0.9254 | 0.9320 → 0.9257 |
| Red recall | 0.8148 → 0.7531 | 0.8642 → 0.7901 | 0.8272 → 0.7654 | 0.8354 → 0.7695 |
| Red f1 | 0.8462 → 0.8299 | 0.9091 → 0.8533 | 0.8874 → 0.8378 | 0.8809 → 0.8404 |
| Red → Green | 1 → 3 | 1 → 1 | 1 → 1 | 1.00 → 1.67 |
| No-Light → Green | 3 → 2 | 1 → 1 | 1 → 1 | 1.67 → 1.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 14.1199 | 14.1200 | 14.1242 |
| 2–5 m depth RMSE (m) | 0.7398 | 0.7398 | 0.7398 |
| Macro F1 | 0.8854 | 0.8854 | 0.8854 |
| No-Light precision | 0.9739 | 0.9739 | 0.9739 |
| No-Light recall | 0.9951 | 0.9951 | 0.9951 |
| No-Light f1 | 0.9844 | 0.9844 | 0.9844 |
| Green precision | 0.9157 | 0.9157 | 0.9157 |
| Green recall | 0.7619 | 0.7619 | 0.7619 |
| Green f1 | 0.8313 | 0.8313 | 0.8313 |
| Red precision | 0.9257 | 0.9257 | 0.9257 |
| Red recall | 0.7695 | 0.7695 | 0.7695 |
| Red f1 | 0.8404 | 0.8404 | 0.8404 |
| Red → Green | 1.6667 | 1.6667 | 1.6667 |
| No-Light → Green | 1.3333 | 1.3333 | 1.3333 |
| Red → Green (sum) | 5 | 5 | 5 |
| No-Light → Green (sum) | 4 | 4 | 4 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000854 | 0.412601 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### integrated-signal-mix-hard-negative-v1 — GT/raw

[Branch / 詳細](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-29-integrated-signal-mix-hard-negative-v1)

主対照（lightweight-only）との差：Macro F1 0.9342 → 0.9241, angle MAE 8.295 → 8.771°, depth RMSE 0.6900 → 0.6848 m, Green precision 0.9416 → 0.9531, recall 0.8730 → 0.8016, Red→Green 2 → 2, No-Light→Green 5 → 3. 誤Green総数は7 → 5。ImVisible fixed test: macro F1 0.9200 → 0.9213, Green recall 0.9491 → 0.9456, false Green 60 → 56. main-onlyとの差は参考であり、構成・深度マスクが異なるため単独要因の効果とはいえない：Macro F1 0.9057 → 0.9241, angle MAE 13.534 → 8.771°, depth RMSE 0.7453 → 0.6848 m, Green precision 0.9268 → 0.9531, recall 0.7857 → 0.8016, Red→Green 3 → 2, No-Light→Green 5 → 3.。誤認識件数は同一画像の3 seed分の予測を合算した値で、独立した危険事象の数ではない。Greenのサンプル数が少なく、固定testの探索的比較は実環境での横断安全性を保証しない。TFLiteはPCのCPU評価であり、スマートフォンの速度・実歩行距離精度は未測定。

Primary comparison (lightweight-only): Macro F1 0.9342 → 0.9241, angle MAE 8.295 → 8.771°, depth RMSE 0.6900 → 0.6848 m, Green precision 0.9416 → 0.9531, recall 0.8730 → 0.8016, Red→Green 2 → 2, No-Light→Green 5 → 3. Macro F1 worsened; angle worsened; depth improved; false-Green total 7 → 5. ImVisible fixed test: macro F1 0.9200 → 0.9213, Green recall 0.9491 → 0.9456, false Green 60 → 56. Main-only comparison is contextual, not an isolated hard-negative or color effect: Macro F1 0.9057 → 0.9241, angle MAE 13.534 → 8.771°, depth RMSE 0.7453 → 0.6848 m, Green precision 0.9268 → 0.9531, recall 0.7857 → 0.8016, Red→Green 3 → 2, No-Light→Green 5 → 3. Counts sum repeated seed-frame predictions, not unique hazardous events. Small Green support and the held-out exploratory comparison do not establish real-world crossing safety. TFLite evaluation used desktop CPU; phone latency and actual walking-distance accuracy are unmeasured.

GT/rawのみ。固定train/val/testは3727/528/1074枚、FP32、batch 32、100 epoch×seed 42/43/44、epoch 6〜100の検証スコアで重みを選択。ImVisible目視確認済み訓練3653枚のみ（8/4/4）、信号損失0.5、Red/No-Light上位25%の追加CE 0.5。外部test 1044は別評価。

GT/raw only; frozen final train/val/test 3727/528/1074, FP32, batch 32, 100 epochs × seeds 42/43/44, epoch 6–100 validation-only selection with same epoch-100 reference. Reviewed ImVisible train-only 3653 images, 8/4/4 per update, signal weight 0.5 and top 25% in-house No-Light/Red hard-negative extra CE 0.5. External test 1044, separate.

Config: `3b08b4365201c3ad572f`; selected epochs: 80, 65, 67. 300 epoch and selected weight hashes verified, fixed test & external test complete; all six TFLite files verified. Training/evaluation exit 0.

#### 固定test / Fixed test (3-seed means)

| Metric | main-only | rank1 corrected-mask | lightweight-only | Candidate |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9057 | 0.9352 | 0.9342 | 0.9241 |
| 2-point angle MAE (deg) | 13.5340 | 8.1098 | 8.2952 | 8.7713 |
| 2–5 m RMSE (m) | 0.7453 | 0.7331 | 0.6900 | 0.6848 |
| No-Light precision | 0.9800 | 0.9854 | 0.9864 | 0.9831 |
| No-Light recall | 0.9951 | 0.9958 | 0.9944 | 0.9958 |
| No-Light f1 | 0.9875 | 0.9906 | 0.9904 | 0.9894 |
| Green precision | 0.9268 | 0.9250 | 0.9416 | 0.9531 |
| Green recall | 0.7857 | 0.8651 | 0.8730 | 0.8016 |
| Green f1 | 0.8487 | 0.8926 | 0.9053 | 0.8705 |
| Red precision | 0.9320 | 0.9685 | 0.9363 | 0.9472 |
| Red recall | 0.8354 | 0.8807 | 0.8807 | 0.8807 |
| Red f1 | 0.8809 | 0.9224 | 0.9070 | 0.9123 |
| Red→Green (sum) | 3 | 3 | 2 | 2 |
| No-Light→Green (sum) | 5 | 6 | 5 | 3 |

#### 主対照seed別 / Paired primary-control seeds

| Metric (lightweight-only → candidate) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9285 → 0.9273 | 0.9274 → 0.9316 | 0.9468 → 0.9133 | 0.9342 → 0.9241 |
| 2-point angle MAE (deg) | 7.4796 → 7.8429 | 9.8159 → 9.2956 | 7.5900 → 9.1753 | 8.2952 → 8.7713 |
| 2–5 m RMSE (m) | 0.7115 → 0.7280 | 0.6466 → 0.6394 | 0.7120 → 0.6869 | 0.6900 → 0.6848 |
| No-Light precision | 0.9864 → 0.9834 | 0.9864 → 0.9864 | 0.9865 → 0.9793 | 0.9864 → 0.9831 |
| No-Light recall | 0.9947 → 0.9958 | 0.9916 → 0.9947 | 0.9968 → 0.9968 | 0.9944 → 0.9958 |
| No-Light f1 | 0.9906 → 0.9896 | 0.9890 → 0.9906 | 0.9916 → 0.9880 | 0.9904 → 0.9894 |
| Green precision | 0.9024 → 0.9706 | 0.9722 → 0.9459 | 0.9500 → 0.9429 | 0.9416 → 0.9531 |
| Green recall | 0.8810 → 0.7857 | 0.8333 → 0.8333 | 0.9048 → 0.7857 | 0.8730 → 0.8016 |
| Green f1 | 0.8916 → 0.8684 | 0.8974 → 0.8861 | 0.9268 → 0.8571 | 0.9053 → 0.8705 |
| Red precision | 0.9459 → 0.9481 | 0.8902 → 0.9359 | 0.9726 → 0.9577 | 0.9363 → 0.9472 |
| Red recall | 0.8642 → 0.9012 | 0.9012 → 0.9012 | 0.8765 → 0.8395 | 0.8807 → 0.8807 |
| Red f1 | 0.9032 → 0.9241 | 0.8957 → 0.9182 | 0.9221 → 0.8947 | 0.9070 → 0.9123 |
| Red→Green | 1 → 0 | 0 → 1 | 1 → 1 | 0.666667 → 0.666667 |
| No-Light→Green | 3 → 1 | 1 → 1 | 1 → 1 | 1.66667 → 1 |

#### 外部固定test / ImVisible external test

| Metric | rank1 corrected-mask | lightweight-only | Candidate |
|---|---:|---:|---:|
| Macro F1 | 0.9247 | 0.9200 | 0.9213 |
| No-Light precision | 0.9022 | 0.8967 | 0.8913 |
| No-Light recall | 0.9214 | 0.9095 | 0.9238 |
| No-Light f1 | 0.9116 | 0.9030 | 0.9072 |
| Green precision | 0.9512 | 0.9475 | 0.9506 |
| Green recall | 0.9509 | 0.9491 | 0.9456 |
| Green f1 | 0.9509 | 0.9483 | 0.9481 |
| Red precision | 0.9291 | 0.9215 | 0.9350 |
| Red recall | 0.8948 | 0.8962 | 0.8839 |
| Red f1 | 0.9116 | 0.9086 | 0.9087 |
| Red→Green (sum) | 7 | 2 | 5 |
| No-Light→Green (sum) | 49 | 58 | 51 |

| Metric (lightweight-only → candidate) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9309 → 0.9168 | 0.9092 → 0.9238 | 0.9198 → 0.9235 | 0.9200 → 0.9213 |
| No-Light precision | 0.9032 → 0.8871 | 0.8863 → 0.8943 | 0.9005 → 0.8924 | 0.8967 → 0.8913 |
| No-Light recall | 0.9333 → 0.9167 | 0.8905 → 0.9262 | 0.9048 → 0.9286 | 0.9095 → 0.9238 |
| No-Light f1 | 0.9180 → 0.9016 | 0.8884 → 0.9099 | 0.9026 → 0.9102 | 0.9030 → 0.9072 |
| Green precision | 0.9602 → 0.9500 | 0.9351 → 0.9545 | 0.9474 → 0.9474 | 0.9475 → 0.9506 |
| Green recall | 0.9526 → 0.9500 | 0.9474 → 0.9395 | 0.9474 → 0.9474 | 0.9491 → 0.9456 |
| Green f1 | 0.9564 → 0.9500 | 0.9412 → 0.9469 | 0.9474 → 0.9474 | 0.9483 → 0.9481 |
| Red precision | 0.9399 → 0.9261 | 0.9114 → 0.9319 | 0.9132 → 0.9471 | 0.9215 → 0.9350 |
| Red recall | 0.8975 → 0.8730 | 0.8852 → 0.8975 | 0.9057 → 0.8811 | 0.8962 → 0.8839 |
| Red f1 | 0.9182 → 0.8987 | 0.8981 → 0.9144 | 0.9095 → 0.9130 | 0.9086 → 0.9087 |
| Red→Green | 1 → 1 | 0 → 2 | 1 → 2 | 0.666667 → 1.66667 |
| No-Light→Green | 14 → 18 | 25 → 15 | 19 → 18 | 19.3333 → 17 |

#### TFLite fixed test

| Metric | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| Macro F1 | 0.9241 | 0.9241 | 0.9241 |
| 2-point angle MAE (deg) | 8.7713 | 8.7713 | 8.7665 |
| 2–5 m RMSE (m) | 0.6848 | 0.6848 | 0.6849 |
| No-Light precision | 0.9831 | 0.9831 | 0.9831 |
| No-Light recall | 0.9958 | 0.9958 | 0.9958 |
| No-Light f1 | 0.9894 | 0.9894 | 0.9894 |
| Green precision | 0.9531 | 0.9531 | 0.9531 |
| Green recall | 0.8016 | 0.8016 | 0.8016 |
| Green f1 | 0.8705 | 0.8705 | 0.8705 |
| Red precision | 0.9472 | 0.9472 | 0.9472 |
| Red recall | 0.8807 | 0.8807 | 0.8807 |
| Red f1 | 0.9123 | 0.9123 | 0.9123 |
| Red→Green (sum) | 2 | 2 | 2 |
| No-Light→Green (sum) | 3 | 3 | 3 |
| Max image depth p99 error (m) | — | 0.000120 | 0.190259 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean file size MB (decimal) | — | 15.778 | 7.946 |

#### TFLite external test

| Metric | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| Macro F1 | 0.9213 | 0.9213 | 0.9211 |
| No-Light precision | 0.8913 | 0.8913 | 0.8906 |
| No-Light recall | 0.9238 | 0.9238 | 0.9238 |
| No-Light f1 | 0.9072 | 0.9072 | 0.9069 |
| Green precision | 0.9506 | 0.9506 | 0.9506 |
| Green recall | 0.9456 | 0.9456 | 0.9447 |
| Green f1 | 0.9481 | 0.9481 | 0.9476 |
| Red precision | 0.9350 | 0.9350 | 0.9350 |
| Red recall | 0.8839 | 0.8839 | 0.8839 |
| Red f1 | 0.9087 | 0.9087 | 0.9087 |
| Red→Green (sum) | 5 | 5 | 5 |
| No-Light→Green (sum) | 51 | 51 | 51 |


### integrated-color-processing-v1 — GT/raw

[Branch / 詳細](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-29-integrated-color-processing-v1)

Eの学習前に、固定testではなく検証で選択された重みの結果だけを用いた（Green 21枚/seed）。CLAHEのみがmain-onlyに対し誤Green 3→2、F1 0.9067→0.9127、Green recall・角度・深度を改善。単独CLAHEの固定testでは誤Green 8→13、F1 0.9057→0.8830と悪化した。E対Dで追加効果を検証する。EはCLAHEだけを実行、他5候補は未実行。TFLiteにはリサイズ後RGB→Lab LチャネルCLAHE（clip 2.0、8×8格子）→正規化1回が必要で、処理はモデル外。Webの露出補正とは別物。

主対照（D）との差：Macro F1 0.9241 → 0.9206, angle MAE 8.771 → 8.907°, depth RMSE 0.6848 → 0.7117 m, Green precision 0.9531 → 0.9541, recall 0.8016 → 0.8175, Red→Green 2 → 2, No-Light→Green 3 → 3. 誤Green総数は5 → 5。ImVisible fixed test: macro F1 0.9213 → 0.9076, Green recall 0.9456 → 0.9395, false Green 56 → 51. main-onlyとの差は参考であり、構成・深度マスクが異なるため単独要因の効果とはいえない：Macro F1 0.9057 → 0.9206, angle MAE 13.534 → 8.907°, depth RMSE 0.7453 → 0.7117 m, Green precision 0.9268 → 0.9541, recall 0.7857 → 0.8175, Red→Green 3 → 2, No-Light→Green 5 → 3.。誤認識件数は同一画像の3 seed分の予測を合算した値で、独立した危険事象の数ではない。Greenのサンプル数が少なく、固定testの探索的比較は実環境での横断安全性を保証しない。TFLiteはPCのCPU評価であり、スマートフォンの速度・実歩行距離精度は未測定。

Selection before E training: selected validation checkpoints only, Green support 21/seed. CLAHE was the unique candidate improving false Green (3→2), F1 (.9067→.9127), Green recall, angle and depth relative to main-only. Standalone fixed test worsened false Green 8→13 and macro F1 .9057→.8830; not a test win. E vs D is the incremental comparison. Only CLAHE was run; the five other E profiles were not run. TFLite input requires post-resize RGB→Lab L CLAHE (clip 2.0, grid 8×8)→normalize once, outside the graph. App Web-only exposure is not CLAHE.

Primary comparison (D): Macro F1 0.9241 → 0.9206, angle MAE 8.771 → 8.907°, depth RMSE 0.6848 → 0.7117 m, Green precision 0.9531 → 0.9541, recall 0.8016 → 0.8175, Red→Green 2 → 2, No-Light→Green 3 → 3. Macro F1 worsened; angle worsened; depth worsened; false-Green total 5 → 5. ImVisible fixed test: macro F1 0.9213 → 0.9076, Green recall 0.9456 → 0.9395, false Green 56 → 51. Main-only comparison is contextual, not an isolated hard-negative or color effect: Macro F1 0.9057 → 0.9206, angle MAE 13.534 → 8.907°, depth RMSE 0.7453 → 0.7117 m, Green precision 0.9268 → 0.9541, recall 0.7857 → 0.8175, Red→Green 3 → 2, No-Light→Green 5 → 3. Counts sum repeated seed-frame predictions, not unique hazardous events. Small Green support and the held-out exploratory comparison do not establish real-world crossing safety. TFLite evaluation used desktop CPU; phone latency and actual walking-distance accuracy are unmeasured.

GT/rawのみ。固定train/val/testは3727/528/1074枚、FP32、batch 32、100 epoch×seed 42/43/44、epoch 6〜100の検証スコアで重みを選択。ImVisible目視確認済み訓練3653枚のみ（8/4/4）、信号損失0.5、Red/No-Light上位25%の追加CE 0.5。外部test 1044は別評価。

GT/raw only; frozen final train/val/test 3727/528/1074, FP32, batch 32, 100 epochs × seeds 42/43/44, epoch 6–100 validation-only selection with same epoch-100 reference. Reviewed ImVisible train-only 3653 images, 8/4/4 per update, signal weight 0.5 and top 25% in-house No-Light/Red hard-negative extra CE 0.5. External test 1044, separate.

Config: `5d58800d3b0d5c919c22`; selected epochs: 82, 72, 65. 300 epoch and selected weight hashes verified, fixed test & external test complete; all six TFLite files verified. Training/evaluation exit 0.

| Validation-selected color | Macro F1 | Green recall | Angle MAE ° | Depth RMSE m | Red→G | No-Light→G |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.9067 | 0.7460 | 14.7161 | 0.7900 | 3 | 0 |
| signal-saturation-v1 | 0.8946 | 0.7460 | 14.9676 | 0.7817 | 5 | 0 |
| signal-clahe-v1 | 0.9127 | 0.7619 | 14.4323 | 0.7784 | 2 | 0 |
| signal-color-difference-v1 | 0.9025 | 0.7460 | 14.8215 | 0.7895 | 5 | 0 |
| signal-gamma-v1 | 0.8649 | 0.6508 | 14.5232 | 0.7629 | 6 | 1 |
| signal-exposure-saturation-augmentation-v1 | 0.8851 | 0.7143 | 15.4128 | 0.7416 | 3 | 4 |
| signal-white-balance-augmentation-v1 | 0.8911 | 0.7460 | 13.9627 | 0.7924 | 6 | 0 |

#### 固定test / Fixed test (3-seed means)

| Metric | main-only | rank1 corrected-mask | lightweight-only | D | Candidate |
|---|---:|---:|---:|---:|---:|
| Macro F1 | 0.9057 | 0.9352 | 0.9342 | 0.9241 | 0.9206 |
| 2-point angle MAE (deg) | 13.5340 | 8.1098 | 8.2952 | 8.7713 | 8.9072 |
| 2–5 m RMSE (m) | 0.7453 | 0.7331 | 0.6900 | 0.6848 | 0.7117 |
| No-Light precision | 0.9800 | 0.9854 | 0.9864 | 0.9831 | 0.9827 |
| No-Light recall | 0.9951 | 0.9958 | 0.9944 | 0.9958 | 0.9958 |
| No-Light f1 | 0.9875 | 0.9906 | 0.9904 | 0.9894 | 0.9892 |
| Green precision | 0.9268 | 0.9250 | 0.9416 | 0.9531 | 0.9541 |
| Green recall | 0.7857 | 0.8651 | 0.8730 | 0.8016 | 0.8175 |
| Green f1 | 0.8487 | 0.8926 | 0.9053 | 0.8705 | 0.8801 |
| Red precision | 0.9320 | 0.9685 | 0.9363 | 0.9472 | 0.9333 |
| Red recall | 0.8354 | 0.8807 | 0.8807 | 0.8807 | 0.8560 |
| Red f1 | 0.8809 | 0.9224 | 0.9070 | 0.9123 | 0.8925 |
| Red→Green (sum) | 3 | 3 | 2 | 2 | 2 |
| No-Light→Green (sum) | 5 | 6 | 5 | 3 | 3 |

#### 主対照seed別 / Paired primary-control seeds

| Metric (D → candidate) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9273 → 0.9336 | 0.9316 → 0.9180 | 0.9133 → 0.9102 | 0.9241 → 0.9206 |
| 2-point angle MAE (deg) | 7.8429 → 8.2729 | 9.2956 → 8.5715 | 9.1753 → 9.8772 | 8.7713 → 8.9072 |
| 2–5 m RMSE (m) | 0.7280 → 0.7452 | 0.6394 → 0.7037 | 0.6869 → 0.6862 | 0.6848 → 0.7117 |
| No-Light precision | 0.9834 → 0.9854 | 0.9864 → 0.9844 | 0.9793 → 0.9784 | 0.9831 → 0.9827 |
| No-Light recall | 0.9958 → 0.9958 | 0.9947 → 0.9937 | 0.9968 → 0.9979 | 0.9958 → 0.9958 |
| No-Light f1 | 0.9896 → 0.9906 | 0.9906 → 0.9890 | 0.9880 → 0.9880 | 0.9894 → 0.9892 |
| Green precision | 0.9706 → 0.9474 | 0.9459 → 0.9444 | 0.9429 → 0.9706 | 0.9531 → 0.9541 |
| Green recall | 0.7857 → 0.8571 | 0.8333 → 0.8095 | 0.7857 → 0.7857 | 0.8016 → 0.8175 |
| Green f1 | 0.8684 → 0.9000 | 0.8861 → 0.8718 | 0.8571 → 0.8684 | 0.8705 → 0.8801 |
| Red precision | 0.9481 → 0.9467 | 0.9359 → 0.9103 | 0.9577 → 0.9429 | 0.9472 → 0.9333 |
| Red recall | 0.9012 → 0.8765 | 0.9012 → 0.8765 | 0.8395 → 0.8148 | 0.8807 → 0.8560 |
| Red f1 | 0.9241 → 0.9103 | 0.9182 → 0.8931 | 0.8947 → 0.8742 | 0.9123 → 0.8925 |
| Red→Green | 0 → 1 | 1 → 1 | 1 → 0 | 0.666667 → 0.666667 |
| No-Light→Green | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 |

#### 外部固定test / ImVisible external test

| Metric | rank1 corrected-mask | lightweight-only | D | Candidate |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9247 | 0.9200 | 0.9213 | 0.9076 |
| No-Light precision | 0.9022 | 0.8967 | 0.8913 | 0.8692 |
| No-Light recall | 0.9214 | 0.9095 | 0.9238 | 0.9190 |
| No-Light f1 | 0.9116 | 0.9030 | 0.9072 | 0.8932 |
| Green precision | 0.9512 | 0.9475 | 0.9506 | 0.9546 |
| Green recall | 0.9509 | 0.9491 | 0.9456 | 0.9395 |
| Green f1 | 0.9509 | 0.9483 | 0.9481 | 0.9470 |
| Red precision | 0.9291 | 0.9215 | 0.9350 | 0.9191 |
| Red recall | 0.8948 | 0.8962 | 0.8839 | 0.8497 |
| Red f1 | 0.9116 | 0.9086 | 0.9087 | 0.8825 |
| Red→Green (sum) | 7 | 2 | 5 | 4 |
| No-Light→Green (sum) | 49 | 58 | 51 | 47 |

| Metric (D → candidate) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9168 → 0.9090 | 0.9238 → 0.9153 | 0.9235 → 0.8984 | 0.9213 → 0.9076 |
| No-Light precision | 0.8871 → 0.8759 | 0.8943 → 0.8853 | 0.8924 → 0.8463 | 0.8913 → 0.8692 |
| No-Light recall | 0.9167 → 0.9071 | 0.9262 → 0.9190 | 0.9286 → 0.9310 | 0.9238 → 0.9190 |
| No-Light f1 | 0.9016 → 0.8912 | 0.9099 → 0.9019 | 0.9102 → 0.8866 | 0.9072 → 0.8932 |
| Green precision | 0.9500 → 0.9467 | 0.9545 → 0.9573 | 0.9474 → 0.9597 | 0.9506 → 0.9546 |
| Green recall | 0.9500 → 0.9342 | 0.9395 → 0.9447 | 0.9474 → 0.9395 | 0.9456 → 0.9395 |
| Green f1 | 0.9500 → 0.9404 | 0.9469 → 0.9510 | 0.9474 → 0.9495 | 0.9481 → 0.9470 |
| Red precision | 0.9261 → 0.9145 | 0.9319 → 0.9142 | 0.9471 → 0.9286 | 0.9350 → 0.9191 |
| Red recall | 0.8730 → 0.8770 | 0.8975 → 0.8730 | 0.8811 → 0.7992 | 0.8839 → 0.8497 |
| Red f1 | 0.8987 → 0.8954 | 0.9144 → 0.8931 | 0.9130 → 0.8590 | 0.9087 → 0.8825 |
| Red→Green | 1 → 1 | 2 → 2 | 2 → 1 | 1.66667 → 1.33333 |
| No-Light→Green | 18 → 19 | 15 → 14 | 18 → 14 | 17 → 15.6667 |

#### TFLite fixed test

| Metric | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| Macro F1 | 0.9206 | 0.9206 | 0.9206 |
| 2-point angle MAE (deg) | 8.9072 | 8.9072 | 8.9074 |
| 2–5 m RMSE (m) | 0.7117 | 0.7117 | 0.7116 |
| No-Light precision | 0.9827 | 0.9827 | 0.9827 |
| No-Light recall | 0.9958 | 0.9958 | 0.9958 |
| No-Light f1 | 0.9892 | 0.9892 | 0.9892 |
| Green precision | 0.9541 | 0.9541 | 0.9541 |
| Green recall | 0.8175 | 0.8175 | 0.8175 |
| Green f1 | 0.8801 | 0.8801 | 0.8801 |
| Red precision | 0.9333 | 0.9333 | 0.9333 |
| Red recall | 0.8560 | 0.8560 | 0.8560 |
| Red f1 | 0.8925 | 0.8925 | 0.8925 |
| Red→Green (sum) | 2 | 2 | 2 |
| No-Light→Green (sum) | 3 | 3 | 3 |
| Max image depth p99 error (m) | — | 0.000065 | 0.094884 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean file size MB (decimal) | — | 15.778 | 7.946 |

#### TFLite external test

| Metric | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| Macro F1 | 0.9076 | 0.9076 | 0.9076 |
| No-Light precision | 0.8692 | 0.8692 | 0.8692 |
| No-Light recall | 0.9190 | 0.9190 | 0.9190 |
| No-Light f1 | 0.8932 | 0.8932 | 0.8932 |
| Green precision | 0.9546 | 0.9546 | 0.9546 |
| Green recall | 0.9395 | 0.9395 | 0.9395 |
| Green f1 | 0.9470 | 0.9470 | 0.9470 |
| Red precision | 0.9191 | 0.9191 | 0.9191 |
| Red recall | 0.8497 | 0.8497 | 0.8497 |
| Red f1 | 0.8825 | 0.8825 | 0.8825 |
| Red→Green (sum) | 4 | 4 | 4 |
| No-Light→Green (sum) | 47 | 47 | 47 |


## 学習済みモデルのTFLite評価 / Trained TFLite evaluation

GT/rawで学習済みの統合V3/V4共通1位と、EfficientNet-B0＋軽量デコーダーを比較した。seed 42・43・44の検証選定重みをFP32とFP16の両方に変換し、自前テスト1,074枚とImVisibleテスト1,044枚で評価した。F1はmacro平均。

The shared Integrated V3/V4 winner and EfficientNet-B0 with the lightweight decoder were compared using the GT/raw checkpoints selected on validation for seeds 42, 43 and 44. Both TFLite formats were tested on 1,074 in-house images and 1,044 ImVisible images. F1 is macro-averaged.

| 構成 / Configuration | 形式 / Format | 容量 (MiB) | CPU中央値 / Median (ms) | CPU P90 (ms) | 2点角度 MAE (°) | 直接角度 MAE (°) | 2–5 m RMSE (m) | 自前 F1 | ImVisible F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0＋従来デコーダー | FP32 | 21.79 | 25.92 | 26.47 | 8.110 | 6.473 | 0.7331 | 0.9352 | 0.9247 |
| B0＋従来デコーダー | FP16 | 10.96 | 25.91 | 26.47 | 8.108 | 6.473 | 0.7334 | 0.9352 | 0.9244 |
| B0＋軽量デコーダー | FP32 | 15.05 | 9.15 | 9.57 | 8.295 | 6.334 | 0.6900 | 0.9342 | 0.9200 |
| B0＋軽量デコーダー | FP16 | 7.58 | 9.13 | 9.57 | 8.304 | 6.331 | 0.6901 | 0.9342 | 0.9200 |

CPUはWindowsのAMD Ryzen 7 9700X、TFLite XNNPACK・4スレッド。横256×縦512の画像を1枚ずつ入力し、各ファイルの自前テストの先頭10枚を除いたTFLite呼び出し時間を計測した。表の中央値とP90は各seedの値を平均した。FP16は重みを半精度で格納し、入力と出力はFP32。

CPU inference was measured on Windows with an AMD Ryzen 7 9700X and TFLite XNNPACK using four threads. One 256 × 512 image was passed per call. The first 10 in-house images per model were excluded. The reported median and P90 are means of the seed-level statistics. FP16 stores weights in half precision and keeps FP32 input and output.

FP16同士では、軽量型で容量が30.9%、CPU推論中央値が64.8%減り、2〜5 m RMSEが4.33 cm改善した。2点角度MAEは0.196°増え、直接角度MAEは0.142°減った。近距離深度は3 seedすべてで改善した。2点角度はseed 42・44で改善し、43で大きく悪化した。入口の推定位置で読んだ深度MAEは0.9265 mから0.9332 mに増えた。自前GreenのF1は89.26%から90.53%に改善し、RedのF1は92.24%から90.70%に低下した。

Between the FP16 models, the lightweight decoder reduced file size by 30.9%, median CPU time by 64.8% and 2–5 m RMSE by 4.33 cm. Two-point angle MAE increased by 0.196°, while direct angle MAE decreased by 0.142°. Near-depth RMSE improved for every seed. The two-point angle improved for seeds 42 and 44 and worsened substantially for seed 43. Depth MAE sampled at the predicted entrance went from 0.9265 m to 0.9332 m. In-house Green F1 rose from 89.26% to 90.53%, while Red F1 fell from 92.24% to 90.70%.

[seed別・クラス別の結果 / Per-seed and per-class results](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1#学習済みモデルのtflite評価--trained-tflite-evaluation) · [学習済み軽量モデル / Trained lightweight exports](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1/models/recommended)

### 4段軽量モデルの量子化 / Quantization of the lightweight model

GT/raw・3 seedで、FP16と同じ選定重みをINT8に量子化した。自前テスト1,074枚で容量7.58→4.63 MiB、PC推論中央値9.86→6.22 ms、2点角度MAE 8.304→25.109°、2〜5 mの画素深度RMSE 0.6901→0.9189 m、入口距離MAE 0.9332→2.4756 m、信号macro F1 0.9342→0.8721。総合候補はFP16を維持する。重みINT8・中間INT16は4.75 MiBで、3 seedの変換と短時間計測まで実施した。 [量子化ブランチの結果と実行方法](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-integrated-tflite-quantization-v1#結果--results)

Across three matched GT/raw seeds, INT8 reduced the FP16 model from 7.58 to 4.63 MiB and reduced median PC inference time from 9.86 to 6.22 ms. Two-point angle MAE rose from 8.304° to 25.109°, 2–5 m pixel RMSE rose from 0.6901 to 0.9189 m, and in-house signal macro F1 fell from 0.9342 to 0.8721. FP16 remains the candidate. INT8 weights with INT16 activations produced 4.75 MiB files with CPU smoke results. [Results and usage](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-integrated-tflite-quantization-v1#結果--results)

## TFLite変換 / TFLite export

統合実験の[変換済みモデル72本](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1/models)をダウンロードできます。FP32・FP16は各36本です。

Download the [72 integrated TFLite models](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1/models) (36 FP32 and 36 FP16 exports).

FP32・FP16の変換手順は [TFLite変換](TFLITE_EXPORT.md) を参照してください。
See [TFLite export](TFLITE_EXPORT.md) for FP32 and FP16 conversion.

保存済みの [TFLite評価一覧](TFLITE_RESULTS.md) には、2026-12-15時点で全テスト評価を確認した17ブランチと、今回の軽量デコーダー比較を掲載した。統合V3/V4の共通1位はFP16で10.96 MiB、2点角度MAE 8.108°、2～5 m RMSE 0.7334 m、自前信号macro F1 0.9352。局所的な深度差と未評価の構成も一覧に記載した。

See the [saved TFLite evaluation index](TFLITE_RESULTS.md) for branch coverage, FP32/FP16 accuracy and file sizes, and depth conversion discrepancies.
