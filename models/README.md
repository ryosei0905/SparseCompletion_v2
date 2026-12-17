# モデル一覧と入出力 / Model catalogue and tensor contract

## 第一候補 / Recommended download

[FP16・seed 44・epoch 87](recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp16.tflite) · [他のseedとFP32 / All six variants](recommended/)

このモデルは `2026-12-15-integrated-mobile-comparison-v1` の `decoder` 構成（`cba54ab97556df5a8042`）をGT/rawで学習したもの。GTは深度センサの実測値を教師にした条件、rawは横断歩道4点を元のアノテーション順で扱う条件。

This is the `decoder` configuration of [the mobile comparison experiment](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1). GT uses sensor depth for supervision. Raw retains the original annotation point order.

## 比較用のモデル / Historical comparisons

| 実験 / Experiment | フォルダ / Folder | 構成 / Configuration prefixes | ファイル数 / Files |
| --- | --- | --- | ---: |
| 統合V1 / Integrated V1 | [`integrated-v1`](archive/integrated-v1/) | `geometry-depth`、`integrated-standard`、`no-external-midpoint-entrance`、`imvisible-v1-grid-uniform` | 24 |
| 統合V2 / Integrated V2 | [`integrated-v2`](archive/integrated-v2/) | `integrated-original`、`no-external-grid-entrance`、`imvisible-v1-midpoint-uniform` | 18 |
| 旧統合V3 / Historical integrated V3 | [`historical-integrated-v3`](archive/historical-integrated-v3/) | `integrated-original` | 6 |
| 修正マスクV3 / Corrected-mask V3 | [`corrected-mask-v3`](archive/corrected-mask-v3/) | `shared-winner` | 6 |
| 修正マスクV4 / Corrected-mask V4 | [`corrected-mask-v4`](archive/corrected-mask-v4/) | `no-external-grid-entrance`、`imvisible-v1-midpoint-uniform` | 12 |

`shared-winner` は修正マスクV3/V4共通1位の従来デコーダー版。V4の比較にも同じ重みを使用した。詳細は[マニフェスト](manifest.csv)の `branch`、`run`、`selected_epoch` を参照。
The shared V3/V4 winner uses the standard decoder. Its files are listed under corrected-mask V3 and were reused for the V4 comparison. See the [manifest](manifest.csv) for the source branch, run and selected epoch.

## 第一候補の入出力 / Recommended model I/O

`serving_default` の入力名は `image`。FP32のRGB、NHWC、形状 `[1, 512, 256, 3]`、画素値0〜1。出力もFP32。アプリ側では出力名で対応させる。

The named signature is `serving_default`. Pass an FP32 RGB tensor named `image` in NHWC layout, shaped `[1, 512, 256, 3]`, with values in [0, 1]. Outputs are FP32 and can be matched by name.

| 出力名 / Name | 形状 / Shape | 内容 / Meaning |
| --- | --- | --- |
| `light` | `[1, 3]` | 信号のスコア / Signal logits, No-Light → Green → Red |
| `depth` | `[1, 512, 256, 1]` | カメラ画像座標の深度（m） / Depth map in meters |
| `keypoints` | `[1, 4, 4, 2]` | 横断歩道候補ごとの4点 / Four normalized points per crossing candidate |
| `angle_vector` | `[1, 4, 2]` | 横断歩道候補ごとの倍角ベクトル / Doubled-angle vector per crossing candidate |
| `objectness` | `[1, 4]` | 横断歩道の有無のスコア / Crossing-presence logits |
| `bbox` | `[1, 4, 4]` | 横断歩道候補の矩形 / Crossing candidate bounding boxes |

GT/rawの4点では、点0・1の中点と点2・3の中点を結んで中心線角度を算出する。出力や後処理は[学習ブランチ](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1)を参照。
For GT/raw four-point outputs, compute the centerline angle between the midpoints of points 0–1 and points 2–3. See the [training branch](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1) for the implementation and evaluation.
