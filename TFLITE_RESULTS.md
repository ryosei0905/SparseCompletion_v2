# 保存済みTFLite評価 / Saved TFLite evaluations

**更新:** 2026-12-24には41ブランチ・630モデルの再変換と全テスト評価が完了した。[最新の全件結果とFP16深度差の確認](reports/tflite_rerun_20261224/README.md)を参照。以下は2026-12-15時点の記録である。

**Update:** The fresh export and full-test evaluation of 630 models across 41 branches was completed on 2026-12-24. See the [latest full audit and FP16 depth check](reports/tflite_rerun_20261224/README.md). The section below is the 2026-12-15 snapshot.

確認日 2026-12-15。v2の現在の25実験ブランチを対象にした。変換済みは19ブランチ、そのうちテスト評価済みは17ブランチ。残り2ブランチは変換を確認し、6ブランチには通常の出力先にTFLite変換・評価の記録がなかった。旧統合V3の保存済み結果も後段に掲載する。

Audit of the 25 current v2 experiment branches. Nineteen have conversion records, including 17 with full test results. Historical Integrated V3 is listed separately.

統合実験の[変換済みモデル72本](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1/models)をダウンロードできます。FP32・FP16は各36本です。

Download the [72 integrated TFLite models](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1/models) (36 FP32 and 36 FP16 exports).

**第一候補 / Recommended download** · [B0＋4段軽量深度デコーダー FP16](https://github.com/ryosei0905/SparseCompletion_v2/blob/2026-12-15-integrated-tflite-models-v1/models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp16.tflite)（GT/raw、seed 44、epoch 87）。[他のseed・FP32](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1/models/recommended)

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

## 最終候補 / Deployment candidates

2026-12-15時点で評価済みの候補。 / Candidates evaluated as of 2026-12-15.

| GT/raw構成 | TFLite形式 | 容量 (MiB) | 2点角度MAE (°) ↓ | 直接角度MAE (°) ↓ | 2–5 m RMSE (m) ↓ | 自前 macro F1 ↑ | ImVisible macro F1 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 統合V3/V4 共通1位（修正マスク） | FP32 | 21.79 | 8.110 | 6.473 | 0.7331 | 0.9352 | 0.9247 |
| 統合V3/V4 共通1位（修正マスク） | FP16 | 10.96 | 8.108 | 6.473 | 0.7334 | 0.9352 | 0.9244 |
| 単独軽量化実験（2026-12-09） | FP32 | 15.02 | 13.981 | — | 0.7404 | 0.8911 | — |
| 単独軽量化実験（2026-12-09） | FP16 | 7.56 | 13.978 | — | 0.7403 | 0.8928 | — |
| 元のmain-only | FP16 | 10.95 | 13.534 | — | 0.7456 | 0.9057 | — |

共通1位は構成ID `225dc4fbfc54de6f1c47`。v4の順位1はv3の同じ学習を再利用する。自前テスト1,074枚、ImVisible 1,044枚、各3 seed平均。GT/rawの共通1位ではFP16化で容量が約半分になり、信号の自前macro F1は同じだった。

### 深度の局所差 / Local depth differences

- 評価済み構成の自前テストでは、FP16と同一重みのPyTorchの平均指標の差は、最大で2点角度0.0243°、2～5 m RMSE 0.000801 m、信号macro F1 0.001943だった。
- 変換確認用の3画像では、共通1位のFP16とPyTorchの**画素単位の深度差**が最大1.58 m。画像ごとのP99の最大値は0.433 m。自前テストの入口2～5 mで、推定位置から読んだ深度のMAEはFP32 0.9246 m、FP16 0.9265 m。平均の誤差と局所的な変換差を併記する。
- 変換記録の基準（最大5 cmまたは画像ごとのP99が1 cm超）では、集計した240組中、FP32で1組、FP16で213組にフラグが付いた。これは3画像での変換差であり、全テストの誤差率ではない。
- 評価記録にはスマートフォン実機の推論時間は含まれていない。

## 現行ブランチごとの確認 / Current branch coverage

構成数は教師条件×モデル構成で数える。各構成は通常3 seed。容量は保存ファイルのうち各精度の最小値。エンコーダー比較では候補の変換記録があり、同ディレクトリの全テストは元の `main-only` 対照のみ。学習順比較にも変換結果がある。

| ブランチ / Branch | 変換済み構成 / Exported | テスト済み構成 / Tested | テスト済み教師条件 / Tested conditions | 最小FP32 / FP16 (MiB) |
| --- | ---: | ---: | --- | ---: |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | 12 | 12 | gt/canonical・gt/raw・pseudo/canonical・pseudo/raw | 21.77 / 10.95 |
| [2026-12-01-import-godofinvoker44-main](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | 4 | 4 | gt/raw・gt/canonical・pseudo/canonical・pseudo/raw | 21.79 / 10.96 |
| [2026-12-04-augmentation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | 6 | 6 | gt/raw・pseudo/canonical・pseudo/raw | 21.77 / 10.95 |
| [2026-12-04-signal-imvisible-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1) | 2 | 2 | gt/raw・pseudo/raw | 21.77 / 10.95 |
| [2026-12-05-angle-four-point-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v2-bbox-height) | 6 | 6 | gt/raw・pseudo/raw | 21.79 / 10.96 |
| [2026-12-05-signal-imvisible-v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2) | 2 | 2 | gt/raw・pseudo/raw | 21.77 / 10.95 |
| [2026-12-06-angle-native-geometry-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height) | 6 | 6 | gt/raw・pseudo/raw | 21.76 / 10.95 |
| [2026-12-07-angle-four-point-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1) | 6 | 6 | gt/raw・pseudo/raw | 21.77 / 10.95 |
| [2026-12-07-angle-four-point-v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v2) | 0 | 0 | — | — / — |
| [2026-12-07-angle-native-geometry-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1) | 6 | 6 | gt/raw・pseudo/raw | 21.75 / 10.94 |
| [2026-12-07-angle-native-geometry-v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v2) | 0 | 0 | — | — / — |
| [2026-12-07-angle-spatial-grid-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-spatial-grid-v1) | 2 | 2 | gt/raw・pseudo/raw | 21.85 / 10.99 |
| [2026-12-07-angle-spatial-grid-v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-spatial-grid-v2) | 0 | 0 | — | — / — |
| [2026-12-08-depth-near-range-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-08-depth-near-range-v1) | 2 | 2 | gt/raw・pseudo/raw | 21.77 / 10.95 |
| [2026-12-09-depth-entrance-loss-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-entrance-loss-v1) | 2 | 2 | gt/raw・pseudo/raw | 21.77 / 10.95 |
| [2026-12-09-depth-lightweight-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-lightweight-v1) | 2 | 2 | gt/raw・pseudo/raw | 15.02 / 7.56 |
| [2026-12-10-encoder-comparison-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-encoder-comparison-v1) | 10 | 0 | — | 11.47 / 5.78 |
| [2026-12-10-pipeline-schedule-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-pipeline-schedule-v1) | 1 | 0 | — | 21.77 / 10.95 |
| [2026-12-11-integrated-multitask-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-11-integrated-multitask-v1) | 4 | 4 | gt/raw | 21.77 / 10.95 |
| [2026-12-12-integrated-multitask-v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-12-integrated-multitask-v2) | 3 | 3 | gt/raw | 21.78 / 10.95 |
| [2026-12-14-depth-missing-mask-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-missing-mask-v1) | 0 | 0 | — | — / — |
| [2026-12-14-depth-zoned-rmse-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-depth-zoned-rmse-v1) | 0 | 0 | — | — / — |
| [2026-12-14-integrated-depth-mask-v3](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v3) | 1 | 1 | gt/raw | 21.79 / 10.96 |
| [2026-12-14-integrated-depth-mask-v4](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v4) | 2 | 2 | gt/raw | 21.78 / 10.95 |
| [2026-12-15-signal-imvisible-v3](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-signal-imvisible-v3) | 0 | 0 | — | — / — |

## 全テスト構成 / All tested configurations

各セルは **FP32 / FP16**。自前テストの角度・深度・信号と、記録のあるImVisible信号を掲載。表の「—」は評価記録の値がないことを示す。

| ブランチ / Branch | 構成 / Run | 教師条件 | 容量 (MiB) | 2点角度MAE (°) | 直接角度MAE (°) | 2–5 m RMSE (m) | 自前macro F1 | ImVisible macro F1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/bbox-only/gt_canonical` | gt/canonical | 21.79 / 10.96 | 14.114 / 14.116 | — / — | 0.7114 / 0.7114 | 0.8970 / 0.8970 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/bbox-only/gt_raw` | gt/raw | 21.79 / 10.96 | 13.506 / 13.530 | — / — | 0.7236 / 0.7238 | 0.9006 / 0.9006 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/bbox-only/pseudo_canonical` | pseudo/canonical | 21.79 / 10.96 | 10.642 / 10.646 | — / — | 1.3828 / 1.3829 | 0.9409 / 0.9409 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/bbox-only/pseudo_raw` | pseudo/raw | 21.79 / 10.96 | 8.310 / 8.305 | — / — | 1.4097 / 1.4098 | 0.9286 / 0.9286 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/height-only/gt_canonical` | gt/canonical | 21.77 / 10.95 | 14.433 / 14.422 | — / — | 0.7356 / 0.7354 | 0.9049 / 0.9041 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/height-only/gt_raw` | gt/raw | 21.77 / 10.95 | 14.878 / 14.871 | — / — | 0.7443 / 0.7445 | 0.9107 / 0.9107 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/height-only/pseudo_canonical` | pseudo/canonical | 21.77 / 10.95 | 11.230 / 11.232 | — / — | 1.3914 / 1.3913 | 0.9369 / 0.9369 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/height-only/pseudo_raw` | pseudo/raw | 21.77 / 10.95 | 9.596 / 9.601 | — / — | 1.4125 / 1.4125 | 0.9400 / 0.9400 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/main-only/gt_canonical` | gt/canonical | 21.77 / 10.95 | 15.927 / 15.938 | — / — | 0.7365 / 0.7365 | 0.8840 / 0.8840 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/main-only/gt_raw` | gt/raw | 21.77 / 10.95 | 13.534 / 13.534 | — / — | 0.7454 / 0.7456 | 0.9057 / 0.9057 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/main-only/pseudo_canonical` | pseudo/canonical | 21.77 / 10.95 | 11.416 / 11.411 | — / — | 1.4074 / 1.4075 | 0.9350 / 0.9350 | — / — |
| [2026-12-01-auxiliary-task-ablation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | `auxiliary_task_ablation_v1/main-only/pseudo_raw` | pseudo/raw | 21.77 / 10.95 | 9.386 / 9.384 | — / — | 1.4012 / 1.4014 | 0.9410 / 0.9410 | — / — |
| [2026-12-01-import-godofinvoker44-main](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | `final_baseline_gt_raw_100_fp32` | gt/raw | 21.79 / 10.96 | 13.719 / 13.730 | — / — | 0.7232 / 0.7230 | 0.9014 / 0.9014 | — / — |
| [2026-12-01-import-godofinvoker44-main](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | `final_import_grid_100_fp32/gt_canonical` | gt/canonical | 21.79 / 10.96 | 14.673 / 14.673 | — / — | 0.7256 / 0.7255 | 0.9016 / 0.9016 | — / — |
| [2026-12-01-import-godofinvoker44-main](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | `final_import_grid_100_fp32/pseudo_canonical` | pseudo/canonical | 21.79 / 10.96 | 11.434 / 11.443 | — / — | 1.3886 / 1.3887 | 0.9369 / 0.9369 | — / — |
| [2026-12-01-import-godofinvoker44-main](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | `final_import_grid_100_fp32/pseudo_raw` | pseudo/raw | 21.79 / 10.96 | 8.836 / 8.831 | — / — | 1.3952 / 1.3953 | 0.9264 / 0.9264 | — / — |
| [2026-12-04-augmentation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | `augmentation_v1/photometric-flip/gt_raw` | gt/raw | 21.77 / 10.95 | 13.883 / 13.883 | — / — | 0.7870 / 0.7867 | 0.9043 / 0.9031 | — / — |
| [2026-12-04-augmentation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | `augmentation_v1/photometric-flip/pseudo_canonical` | pseudo/canonical | 21.77 / 10.95 | 11.083 / 11.078 | — / — | 1.4344 / 1.4343 | 0.9335 / 0.9335 | — / — |
| [2026-12-04-augmentation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | `augmentation_v1/photometric-flip/pseudo_raw` | pseudo/raw | 21.77 / 10.95 | 8.618 / 8.624 | — / — | 1.4533 / 1.4532 | 0.9355 / 0.9355 | — / — |
| [2026-12-04-augmentation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | `augmentation_v1/photometric/gt_raw` | gt/raw | 21.77 / 10.95 | 13.964 / 13.975 | — / — | 0.7239 / 0.7236 | 0.8926 / 0.8935 | — / — |
| [2026-12-04-augmentation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | `augmentation_v1/photometric/pseudo_canonical` | pseudo/canonical | 21.77 / 10.95 | 11.547 / 11.541 | — / — | 1.4082 / 1.4081 | 0.9374 / 0.9374 | — / — |
| [2026-12-04-augmentation-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | `augmentation_v1/photometric/pseudo_raw` | pseudo/raw | 21.77 / 10.95 | 9.670 / 9.671 | — / — | 1.3945 / 1.3943 | 0.9433 / 0.9433 | — / — |
| [2026-12-04-signal-imvisible-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1) | `signal_imvisible_v1/gt_raw` | gt/raw | 21.77 / 10.95 | 13.995 / 14.005 | — / — | 0.7185 / 0.7185 | 0.8999 / 0.8999 | 0.5039 / 0.5042 |
| [2026-12-04-signal-imvisible-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1) | `signal_imvisible_v1/pseudo_raw` | pseudo/raw | 21.77 / 10.95 | 10.087 / 10.101 | — / — | 1.4053 / 1.4055 | 0.9343 / 0.9343 | 0.5713 / 0.5708 |
| [2026-12-05-angle-four-point-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v2-bbox-height) | `angle_four_point_v1/gt_raw/angle` | gt/raw | 21.79 / 10.96 | 11.612 / 11.604 | — / — | 0.7382 / 0.7380 | 0.9055 / 0.9055 | — / — |
| [2026-12-05-angle-four-point-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v2-bbox-height) | `angle_four_point_v1/gt_raw/midpoint-angle` | gt/raw | 21.79 / 10.96 | 12.074 / 12.076 | — / — | 0.7345 / 0.7346 | 0.9055 / 0.9055 | — / — |
| [2026-12-05-angle-four-point-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v2-bbox-height) | `angle_four_point_v1/gt_raw/midpoint` | gt/raw | 21.79 / 10.96 | 12.537 / 12.548 | — / — | 0.7285 / 0.7285 | 0.8941 / 0.8959 | — / — |
| [2026-12-05-angle-four-point-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v2-bbox-height) | `angle_four_point_v1/pseudo_raw/angle` | pseudo/raw | 21.79 / 10.96 | 8.117 / 8.119 | — / — | 1.3976 / 1.3975 | 0.9431 / 0.9424 | — / — |
| [2026-12-05-angle-four-point-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v2-bbox-height) | `angle_four_point_v1/pseudo_raw/midpoint-angle` | pseudo/raw | 21.79 / 10.96 | 8.453 / 8.455 | — / — | 1.3646 / 1.3644 | 0.9354 / 0.9345 | — / — |
| [2026-12-05-angle-four-point-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v2-bbox-height) | `angle_four_point_v1/pseudo_raw/midpoint` | pseudo/raw | 21.79 / 10.96 | 8.696 / 8.690 | — / — | 1.3916 / 1.3914 | 0.9372 / 0.9372 | — / — |
| [2026-12-05-signal-imvisible-v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2) | `signal_imvisible_v2/gt_raw` | gt/raw | 21.77 / 10.95 | 13.611 / 13.632 | — / — | 0.7338 / 0.7340 | 0.9111 / 0.9111 | 0.9008 / 0.9005 |
| [2026-12-05-signal-imvisible-v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2) | `signal_imvisible_v2/pseudo_raw` | pseudo/raw | 21.77 / 10.95 | 10.295 / 10.301 | — / — | 1.3976 / 1.3979 | 0.9244 / 0.9244 | 0.9164 / 0.9164 |
| [2026-12-06-angle-native-geometry-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height) | `angle_native_geometry_v1/gt_raw/angle` | gt/raw | 21.76 / 10.95 | — / — | 13.021 / 13.027 | 0.7402 / 0.7402 | 0.9032 / 0.9032 | — / — |
| [2026-12-06-angle-native-geometry-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height) | `angle_native_geometry_v1/gt_raw/midpoint-angle` | gt/raw | 21.78 / 10.96 | 14.904 / 14.897 | 11.435 / 11.436 | 0.7482 / 0.7482 | 0.8810 / 0.8810 | — / — |
| [2026-12-06-angle-native-geometry-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height) | `angle_native_geometry_v1/gt_raw/midpoint` | gt/raw | 21.77 / 10.95 | 15.948 / 15.952 | — / — | 0.7261 / 0.7260 | 0.9031 / 0.9031 | — / — |
| [2026-12-06-angle-native-geometry-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height) | `angle_native_geometry_v1/pseudo_raw/angle` | pseudo/raw | 21.76 / 10.95 | — / — | 9.489 / 9.488 | 1.3885 / 1.3886 | 0.9263 / 0.9263 | — / — |
| [2026-12-06-angle-native-geometry-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height) | `angle_native_geometry_v1/pseudo_raw/midpoint-angle` | pseudo/raw | 21.78 / 10.96 | 10.424 / 10.417 | 8.346 / 8.344 | 1.4138 / 1.4136 | 0.9300 / 0.9300 | — / — |
| [2026-12-06-angle-native-geometry-v2-bbox-height](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v2-bbox-height) | `angle_native_geometry_v1/pseudo_raw/midpoint` | pseudo/raw | 21.77 / 10.95 | 12.140 / 12.146 | — / — | 1.3806 / 1.3807 | 0.9281 / 0.9281 | — / — |
| [2026-12-07-angle-four-point-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1) | `angle_four_point_main_only_v1/gt_raw/angle` | gt/raw | 21.77 / 10.95 | 13.082 / 13.073 | — / — | 0.7302 / 0.7304 | 0.8923 / 0.8923 | — / — |
| [2026-12-07-angle-four-point-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1) | `angle_four_point_main_only_v1/gt_raw/midpoint-angle` | gt/raw | 21.77 / 10.95 | 12.840 / 12.849 | — / — | 0.7571 / 0.7570 | 0.8996 / 0.9001 | — / — |
| [2026-12-07-angle-four-point-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1) | `angle_four_point_main_only_v1/gt_raw/midpoint` | gt/raw | 21.77 / 10.95 | 14.371 / 14.364 | — / — | 0.7180 / 0.7179 | 0.8955 / 0.8955 | — / — |
| [2026-12-07-angle-four-point-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1) | `angle_four_point_main_only_v1/pseudo_raw/angle` | pseudo/raw | 21.77 / 10.95 | 9.189 / 9.187 | — / — | 1.4107 / 1.4106 | 0.9286 / 0.9286 | — / — |
| [2026-12-07-angle-four-point-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1) | `angle_four_point_main_only_v1/pseudo_raw/midpoint-angle` | pseudo/raw | 21.77 / 10.95 | 8.590 / 8.593 | — / — | 1.4069 / 1.4069 | 0.9464 / 0.9464 | — / — |
| [2026-12-07-angle-four-point-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-four-point-v1) | `angle_four_point_main_only_v1/pseudo_raw/midpoint` | pseudo/raw | 21.77 / 10.95 | 9.158 / 9.162 | — / — | 1.4031 / 1.4029 | 0.9383 / 0.9383 | — / — |
| [2026-12-07-angle-native-geometry-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1) | `angle_native_geometry_main_only_v1/gt_raw/angle` | gt/raw | 21.75 / 10.94 | — / — | 14.307 / 14.291 | 0.7293 / 0.7294 | 0.9041 / 0.9041 | — / — |
| [2026-12-07-angle-native-geometry-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1) | `angle_native_geometry_main_only_v1/gt_raw/midpoint-angle` | gt/raw | 21.76 / 10.95 | 17.005 / 16.997 | 13.185 / 13.205 | 0.7322 / 0.7319 | 0.8815 / 0.8815 | — / — |
| [2026-12-07-angle-native-geometry-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1) | `angle_native_geometry_main_only_v1/gt_raw/midpoint` | gt/raw | 21.75 / 10.94 | 18.038 / 18.035 | — / — | 0.7213 / 0.7213 | 0.8959 / 0.8959 | — / — |
| [2026-12-07-angle-native-geometry-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1) | `angle_native_geometry_main_only_v1/pseudo_raw/angle` | pseudo/raw | 21.75 / 10.94 | — / — | 9.745 / 9.745 | 1.3986 / 1.3986 | 0.9358 / 0.9358 | — / — |
| [2026-12-07-angle-native-geometry-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1) | `angle_native_geometry_main_only_v1/pseudo_raw/midpoint-angle` | pseudo/raw | 21.76 / 10.95 | 11.715 / 11.712 | 8.903 / 8.903 | 1.4142 / 1.4140 | 0.9378 / 0.9398 | — / — |
| [2026-12-07-angle-native-geometry-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-native-geometry-v1) | `angle_native_geometry_main_only_v1/pseudo_raw/midpoint` | pseudo/raw | 21.75 / 10.94 | 13.073 / 13.074 | — / — | 1.4148 / 1.4150 | 0.9296 / 0.9296 | — / — |
| [2026-12-07-angle-spatial-grid-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-spatial-grid-v1) | `angle_spatial_grid_main_only_v1/gt_raw/spatial-grid` | gt/raw | 21.85 / 10.99 | 15.908 / 15.906 | — / — | 0.7430 / 0.7430 | 0.8973 / 0.8979 | — / — |
| [2026-12-07-angle-spatial-grid-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-07-angle-spatial-grid-v1) | `angle_spatial_grid_main_only_v1/pseudo_raw/spatial-grid` | pseudo/raw | 21.85 / 10.99 | 10.677 / 10.683 | — / — | 1.4072 / 1.4073 | 0.9391 / 0.9391 | — / — |
| [2026-12-08-depth-near-range-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-08-depth-near-range-v1) | `depth_near_range_v1/gt_raw/near-2x` | gt/raw | 21.77 / 10.95 | 13.210 / 13.223 | — / — | 0.6947 / 0.6945 | 0.9022 / 0.9026 | — / — |
| [2026-12-08-depth-near-range-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-08-depth-near-range-v1) | `depth_near_range_v1/pseudo_raw/near-2x` | pseudo/raw | 21.77 / 10.95 | 9.608 / 9.607 | — / — | 1.3853 / 1.3852 | 0.9381 / 0.9381 | — / — |
| [2026-12-09-depth-entrance-loss-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-entrance-loss-v1) | `depth_entrance_loss_v1/gt_raw/entrance-only` | gt/raw | 21.77 / 10.95 | 13.826 / 13.832 | — / — | 0.7197 / 0.7196 | 0.9006 / 0.9006 | — / — |
| [2026-12-09-depth-entrance-loss-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-entrance-loss-v1) | `depth_entrance_loss_v1/pseudo_raw/entrance-only` | pseudo/raw | 21.77 / 10.95 | 9.815 / 9.811 | — / — | 1.3995 / 1.3997 | 0.9274 / 0.9274 | — / — |
| [2026-12-09-depth-lightweight-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-lightweight-v1) | `depth_lightweight_v1/gt_raw/lightweight` | gt/raw | 15.02 / 7.56 | 13.981 / 13.978 | — / — | 0.7404 / 0.7403 | 0.8911 / 0.8928 | — / — |
| [2026-12-09-depth-lightweight-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-lightweight-v1) | `depth_lightweight_v1/pseudo_raw/lightweight` | pseudo/raw | 15.02 / 7.56 | 9.959 / 9.960 | — / — | 1.4171 / 1.4169 | 0.9315 / 0.9315 | — / — |
| [2026-12-11-integrated-multitask-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-11-integrated-multitask-v1) | `integrated_multitask_v1/gt_raw/geometry-depth` | gt/raw | 21.77 / 10.95 | 13.589 / 13.594 | — / — | 0.6718 / 0.6717 | 0.8940 / 0.8940 | 0.5631 / 0.5629 |
| [2026-12-11-integrated-multitask-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-11-integrated-multitask-v1) | `integrated_multitask_v1/gt_raw/integrated-standard` | gt/raw | 21.77 / 10.95 | 12.750 / 12.734 | — / — | 0.6863 / 0.6862 | 0.9040 / 0.9040 | 0.9055 / 0.9055 |
| [2026-12-11-integrated-multitask-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-11-integrated-multitask-v1) | `integrated_search/runs/gt_raw/c45ac4469f8fb3f4098a` | gt/raw | 21.78 / 10.95 | 10.886 / 10.883 | 8.298 / 8.300 | 0.7353 / 0.7352 | 0.8868 / 0.8868 | 0.5518 / 0.5519 |
| [2026-12-11-integrated-multitask-v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-11-integrated-multitask-v1) | `integrated_search/runs/gt_raw/d21508ea0eae35a732a4` | gt/raw | 21.88 / 11.00 | 11.493 / 11.482 | 8.153 / 8.155 | 0.7409 / 0.7411 | 0.9082 / 0.9065 | 0.5704 / 0.5704 |
| [2026-12-12-integrated-multitask-v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-12-integrated-multitask-v2) | `integrated_multitask_v2/gt_raw/integrated-v2` | gt/raw | 21.79 / 10.96 | 10.891 / 10.915 | — / — | 0.6822 / 0.6820 | 0.9150 / 0.9150 | 0.9105 / 0.9105 |
| [2026-12-12-integrated-multitask-v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-12-integrated-multitask-v2) | `integrated_search/runs/gt_raw/0c74447ac61a7cdab97c` | gt/raw | 21.88 / 11.00 | 11.302 / 11.303 | 7.844 / 7.844 | 0.7352 / 0.7354 | 0.8997 / 0.8997 | 0.5319 / 0.5315 |
| [2026-12-12-integrated-multitask-v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-12-integrated-multitask-v2) | `integrated_search/runs/gt_raw/b9f6f284ff2ae6c061c5` | gt/raw | 21.78 / 10.95 | 10.845 / 10.867 | 8.075 / 8.078 | 0.7429 / 0.7421 | 0.9035 / 0.9035 | 0.5923 / 0.5923 |
| 旧統合V3（保存済み） | `integrated_search/archives/integrated_multitask_v3/gt_raw/integrated-v3` | gt/raw | 21.79 / 10.96 | 10.568 / 10.569 | 7.884 / 7.885 | 0.6520 / 0.6520 | 0.9159 / 0.9159 | 0.9108 / 0.9108 |
| [2026-12-14-integrated-depth-mask-v3](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v3) | `integrated_search_depth_mask/runs/gt_raw/225dc4fbfc54de6f1c47` | gt/raw | 21.79 / 10.96 | 8.110 / 8.108 | 6.473 / 6.473 | 0.7331 / 0.7334 | 0.9352 / 0.9352 | 0.9247 / 0.9244 |
| [2026-12-14-integrated-depth-mask-v4](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v4) | `integrated_search_depth_mask/runs/gt_raw/3498d9f58b24f939cd76` | gt/raw | 21.88 / 11.00 | 8.794 / 8.797 | 6.529 / 6.530 | 0.7483 / 0.7483 | 0.9330 / 0.9330 | 0.5881 / 0.5889 |
| [2026-12-14-integrated-depth-mask-v4](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-14-integrated-depth-mask-v4) | `integrated_search_depth_mask/runs/gt_raw/be08ed204bff53cf5c09` | gt/raw | 21.78 / 10.95 | 8.741 / 8.735 | 6.691 / 6.695 | 0.7359 / 0.7360 | 0.9332 / 0.9348 | 0.6628 / 0.6628 |

## 照合元 / Records

- 旧一括変換と評価は `.local/tflite_v2/summary.csv` と `.local/tflite_test/test_mean_by_condition.csv`。
- 統合モデルは `.local/integrated_tflite_20261215/models/summary.csv` と `.local/integrated_tflite_20261215/evaluation/test_mean_by_condition.csv`。
- 補足は `.local/encoder_comparison_v1/<条件>/tflite{,_test}/` と `.local/tflite_pipeline_schedule_v1/`。
- 集計に使った変換記録は構成・条件・seedで重複を除いた240組。FP32/FP16のファイル有無、容量、TFLiteヘッダーを照合した。全自前テストの集計は69構成・各FP32/FP16で、保存済み重みごとの評価結果を使用した。
