# 軽量深度デコーダーの3段化 / Three-stage lightweight depth decoder

## 目的

[統合の4段軽量深度マップ版](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1)の最後のアップ段を省き、推論時間と2〜5 mの入口距離精度への影響を測る。

## 方法

| 構成 | 深度を作る解像度（横×縦） | 最終出力 |
| --- | --- | --- |
| `decoder`（対照） | 128×256 | 256×512の深度マップ |
| `decoder-three-stage` | 64×128 | 256×512の深度マップ |

3段版は第4アップ段とそのスキップ接続を省く。第3アップ段に1×1の深度ヘッドを接続し、最後に双線形補間で横256×縦512へ拡大する。EfficientNet-B0、各ヘッド、ImVisible v2の信号学習、修正済み深度マスク、近距離2倍の深度損失、学習順、検証での重み選定を4段版に揃える。100エポック、seed 42・43・44、FP32、自前バッチ32。GT/rawの4段版は保存済み結果を再利用する。対照が未学習の教師条件では、比較のため両構成を同じ手順で学ぶ。

評価では2〜5 mの画素RMSEと入口距離MAE・P90、角度、信号、FP32・FP16のTFLite容量と同じPC設定での推論時間を比較する。

## 実行方法 / Usage

```powershell
.\START_DEPTH_DECODER_STAGES.cmd --verify --condition all
.\START_DEPTH_DECODER_STAGES.cmd --condition gt/raw
.\START_DEPTH_DECODER_STAGES.cmd --condition gt/raw pseudo/raw
.\START_DEPTH_DECODER_STAGES.cmd --condition all
# 学習の完了後 / After training
.\START_DEPTH_DECODER_STAGES.cmd --tflite --condition gt/raw
```

引数なしはGT/raw。4教師条件を個別・複数指定できる。GT/rawは新規3試行。ほかの条件は保存済み対照がなければ各6試行。比較表とTFLite評価は共有チェックアウトの `.local/integrated_search_depth_mask/mobile/decoder_stages/<条件>/` に保存する。

## 結果

GT/rawの3 seed（42・43・44）が各100エポック完了した。自前テストは1,074枚で、入口の近距離評価は227箇所。ImVisibleのテストは1,044枚。表は検証で選んだ各seedの重みのテスト平均。自前テストを重みの選定には使っていない。

| 指標 / Metric | 4段 / Four stages | 3段 / Three stages |
| --- | ---: | ---: |
| パラメータ数 / Parameters | 3,947,836 | 3,943,868 |
| 全距離の画素深度RMSE / All-range pixel RMSE (m) | 1.698721 | 1.672474 |
| 2〜5 mの画素深度RMSE / 2–5 m pixel RMSE (m) | 0.690041 | 0.711881 |
| 正解入口位置での2〜5 m距離MAE / 2–5 m entrance MAE at annotated location (m) | 0.570920 | 0.641077 |
| 推定入口位置での2〜5 m距離MAE / 2–5 m entrance MAE at predicted location (m) | 0.931560 | 1.060688 |
| 推定入口位置での2〜5 m距離P90 / 2–5 m entrance P90 at predicted location (m) | 2.142375 | 2.473609 |
| 2中点由来の角度MAE / Midpoint-derived angle MAE (°) | 8.295176 | 8.673085 |
| 直接角度MAE / Direct angle MAE (°) | 6.333782 | 6.634214 |
| 自前信号macro F1 / In-house signal macro F1 | 0.934226 | 0.929215 |
| ImVisible信号macro F1 / ImVisible signal macro F1 | 0.919977 | 0.920816 |

選定エポックはseed 42・43・44の順に4段が76・57・87、3段が72・60・73。保存済み重みを再推論し、主要な自前テスト指標が記録と一致した。学習済み3段版のTFLite速度の評価は未実施。

## 考察

3段化で全距離の画素RMSEは2.6 cm改善した。一方、2〜5 mの画素RMSEは2.2 cm、推定入口の距離MAEは12.9 cm、P90は33.1 cm悪化した。推定入口のMAE・P90は3 seedすべてで悪化した。入口を正解位置で指定してもMAEが7.0 cm増えており、入口の位置推定誤差に加え、その位置での深度推定にも影響が出ている。角度と自前信号にも低下があり、パラメータ削減は0.10%だった。近距離を重視する構成では4段版を残す。

## Purpose

Measure the runtime and near-range accuracy impact of removing the final upsampling stage from the integrated lightweight depth decoder.

## Method

The three-stage model predicts depth at 64 × 128 and bilinearly upsamples to the original 256 × 512 output. The usual four-stage control predicts at 128 × 256 before final upsampling. Keep the encoder, other heads, training data and validation selection matched. GT/raw reuses the four-stage checkpoint. Other conditions train the matched four-stage control if needed. Use the commands above for verification, training and FP32/FP16 TFLite evaluation.

## Results

GT/raw completed 100 epochs for seeds 42, 43 and 44. The bilingual table above reports means over the three validation-selected checkpoints on 1,074 in-house test images, 227 eligible near entrances and 1,044 ImVisible test images. Selected epochs were 76/57/87 for four stages and 72/60/73 for three. Replaying the saved weights reproduced the reported in-house metrics. Runtime for the trained three-stage TFLite model remains unmeasured.

## Interpretation

Removing one stage improved all-range pixel RMSE by 2.6 cm. At 2–5 m it increased entrance MAE by 12.9 cm and P90 by 33.1 cm at predicted locations, with both metrics worsening for all three seeds. MAE at annotated locations also rose by 7.0 cm, suggesting that depth at the entrance contributes to the regression alongside localization. With a 0.10% reduction in parameters and weaker orientation and in-house signal results, the four-stage model remains the near-range candidate.
