# 統合モデルのダウンロード / Integrated TFLite downloads

## 第一候補 / Recommended file

**[EfficientNet-B0＋4段軽量深度デコーダー・FP16（seed 44）](models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp16.tflite)**

ファイル名 / Filename · `efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp16.tflite`

| 項目 / Item | 内容 / Detail |
| --- | --- |
| 学習元 / Training branch | [`2026-12-15-integrated-mobile-comparison-v1`](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1) |
| 学習設定 / Profile | `decoder`、構成ID `cba54ab97556df5a8042`、GT/raw |
| 採用重み / Checkpoint | seed 44、epoch 87 |
| ファイル容量 / File size | 7,946,060 bytes（7.58 MiB） |
| モデル形式 / Format | TFLite、FP16重み、FP32入出力 |
| 入力 / Input | RGB、縦512 × 横256、NHWC、0〜1 |

1本試すときはseed 44を使う。3 seedの検証総合スコアは42が0.197350、43が0.168623、44が0.209284で、44が最大だった。

Start with seed 44, epoch 87. It had the highest common validation score among the three seeds. The headline benchmark reports the three-seed mean. See the [model catalogue](models/README.md) for the other files and tensor names.

| seed | 検証選定epoch / Selected epoch | FP16 | FP32 |
| --- | ---: | --- | --- |
| 42 | 76 | [FP16](models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-42-fp16.tflite) | [FP32](models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-42-fp32.tflite) |
| 43 | 57 | [FP16](models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-43-fp16.tflite) | [FP32](models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-43-fp32.tflite) |
| 44 | 87 | [**FP16・第一候補**](models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp16.tflite) | [FP32](models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp32.tflite) |

## 目的 / Purpose

選定済みの単一マルチタスクモデルを配布し、同じ学習条件のFP16・FP32や他の実験結果を追跡できるようにする。
Distribute selected multitask models and make it easy to trace each FP16 or FP32 file back to its training run.

## 方法 / Method

| 場所 / Directory | 内容 / Contents |
| --- | --- |
| [`models/recommended/`](models/recommended/) | 第一候補の構成。3 seed × FP16・FP32の6本 / Six files for the recommended configuration |
| [`models/archive/`](models/archive/) | 比較用66本を実験別に保存 / 66 comparison models grouped by experiment |
| [`models/README.md`](models/README.md) | 実験別のファイル一覧、入力と出力 / Catalogue and tensor contract |
| [`models/manifest.csv`](models/manifest.csv) | 全72本の学習元、選定epoch、容量、SHA-256、旧パス / Provenance, sizes, checksums and previous paths |
| [`docs/`](docs/) | 変換手順と過去の評価一覧 / Export guide and historical evaluation |
| [`tools/`](tools/) | 配布ブランチに保存していた変換ツール / Archived conversion tools |

ファイル名は「構成・教師条件・seed・精度」の順。旧フォルダのファイルも[整理前のコミット](https://github.com/ryosei0905/SparseCompletion_v2/tree/acc8bba55679f0d0d219dc7165b08f1e81496a58/models)に残している。
Filenames include the configuration, supervision, seed and precision. The [previous layout](https://github.com/ryosei0905/SparseCompletion_v2/tree/acc8bba55679f0d0d219dc7165b08f1e81496a58/models) is available at its original revision.

## 結果 / Results

72本（FP16・FP32各36本）。移動前後で全ファイルのSHA-256が一致した。推奨FP16の3 seed平均は、2点角度MAE **8.304°**、2〜5 mの画素深度RMSE **0.6901 m**、自前信号macro F1 **0.9342**。PCのCPU推論中央値の平均は **9.13 ms**。 [同条件での評価](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1#学習済みモデルのtflite評価--trained-tflite-evaluation)

The archive contains 72 binaries, with 36 in each precision. Their SHA-256 digests matched before and after relocation. For the recommended FP16 configuration, the three-seed means were 8.304° two-point angle MAE, 0.6901 m pixel RMSE at 2–5 m, 0.9342 in-house signal macro F1, and 9.13 ms median CPU inference time averaged over seeds. [Matched evaluation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1#学習済みモデルのtflite評価--trained-tflite-evaluation)

## 考察 / Interpretation

4段軽量FP16は、従来デコーダーのFP16と比べて約31%小さく、2〜5 mの画素深度RMSEも小さい。2中点由来の角度MAEは従来型の方が0.196°小さい。スマホ実機の速度は未計測。 [保存済みのTFLite評価](https://github.com/ryosei0905/SparseCompletion_v2/blob/main/TFLITE_RESULTS.md)

Compared with the standard-decoder FP16 model, the recommended version is approximately 31% smaller and has lower 2–5 m pixel-depth RMSE. The standard decoder has a 0.196° advantage in two-point angle MAE. Smartphone runtime is pending. [Saved TFLite evaluation](https://github.com/ryosei0905/SparseCompletion_v2/blob/main/TFLITE_RESULTS.md)
