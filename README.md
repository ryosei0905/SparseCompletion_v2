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

4教師条件の照合、37件のテスト、GT/rawとPseudo/canonicalの実データによるCUDA更新・評価を確認した。初期重みのFP32・FP16 TFLite変換と出力の照合も通過した。3段版は3,943,868パラメータ、4段版は3,947,836。本学習後の精度・速度は未計測。

## 考察

パラメータ数の減少は3,968（約0.1%）。この構成の狙いは、容量よりも高解像度でのアップ段を省くことによる推論時間の差。細い境界や入口周辺の精度はテストと変換後の計測で確認する。

## Purpose

Measure the runtime and near-range accuracy impact of removing the final upsampling stage from the integrated lightweight depth decoder.

## Method

The three-stage model predicts depth at 64 × 128 and bilinearly upsamples to the original 256 × 512 output. The usual four-stage control predicts at 128 × 256 before final upsampling. Keep the encoder, other heads, training data and validation selection matched. GT/raw reuses the four-stage checkpoint. Other conditions train the matched four-stage control if needed. Use the commands above for verification, training and FP32/FP16 TFLite evaluation.

## Results

Verified all four condition inputs, 37 tests, real-data CUDA updates for GT/raw and pseudo/canonical, and FP32/FP16 TFLite outputs for initialized weights. The parameter count decreased from 3,947,836 to 3,943,868. Full training and benchmark results are pending.

## Interpretation

The comparison targets the compute of the final high-resolution stage. Examine entrance distance error and tail error together with runtime and file size.
