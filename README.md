# 統合モデルのTFLiteファイル / Integrated TFLite models

## 目的 / Purpose

統合学習で選定した重みのTFLite版を参照・ダウンロードできるようにする。
This branch provides the TFLite exports of selected checkpoints from the integrated experiments.

## 方法 / Method

元の実験名、構成、学習条件、seedを保った階層でモデルを保存した。
[一覧表](models/manifest.csv) には選定エポック、ファイル容量、SHA-256を記載した。
The directory hierarchy preserves the source experiment, configuration, training condition and seed.
The [manifest](models/manifest.csv) records the selected epoch, file size and SHA-256 of each export.

`2026-12-13-integrated-multitask-v3` は変換元を示す過去のブランチ名。現在もモデルと対応する選定エポックはこの保存ブランチの一覧で確認できる。
`2026-12-13-integrated-multitask-v3` is a historical source branch name. Its exported models and selected epochs are preserved here.

## 結果 / Results

| 元の実験 / Source experiment | FP32 | FP16 |
| --- | ---: | ---: |
| 2026-12-11-integrated-multitask-v1 | 12 | 12 |
| 2026-12-12-integrated-multitask-v2 | 9 | 9 |
| 2026-12-13-integrated-multitask-v3 | 3 | 3 |
| 2026-12-14-integrated-depth-mask-v3 | 3 | 3 |
| 2026-12-14-integrated-depth-mask-v4 | 6 | 6 |
| 2026-12-15-integrated-mobile-comparison-v1 (EfficientNet-B0 + lightweight decoder) | 3 | 3 |
| 合計 / Total | 36 | 36 |

## 考察 / Interpretation

FP16は保存容量をおよそ半分にできる。候補を選ぶ際は、信号・角度の精度に加え、深度の局所差も確認する。
FP16 exports take roughly half the storage. Compare signal and angle accuracy and check local depth differences when choosing a deployment candidate.

[評価一覧 / Evaluation results](https://github.com/ryosei0905/SparseCompletion_v2/blob/main/TFLITE_RESULTS.md)
