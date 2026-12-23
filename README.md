# 最終深度アップ段の畳み込み軽量化 / Lightweight convolution in the final depth up-block

Branch: `2026-12-23-depth-lightweight-final-conv-v1`

## 日本語

### 目的

デコーダーのパラメータ数を大きく減らした実験では角度や信号の精度が悪化した。そこで、スマホの計算時間に影響しそうな高解像度側の畳み込みを一層だけ変更し、精度を保ちながら計算量を減らせるか調べる。対象は横256×縦512の出力に近い最終アップ段`up4`の2つ目の3×3畳み込み。同条件の[`main-only`基準モデル](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と対照比較する。

### 方法

- EfficientNet-B0、4段の従来型深度デコーダー、信号・物体有無・4点・深度の各出力を維持する。bboxとカメラ高さは出力・損失ともなし。
- `up4`の2つ目の通常の3×3畳み込み（32→32チャネル）だけを、チャネルごとの3×3畳み込みと、チャネル間を混ぜる1×1畳み込みに置き換える。`up4`の最初の3×3、他の3段、正規化、活性化、スキップ接続、出力サイズは変えない。共有部分の初期重みは同じseedの対照と一致させる。
- 共有`final`の同一分割（train 3,727、valid 528、test 1,074枚）、100エポック、seed 42／43／44、FP32（TF32無効）、バッチ32。GT/pseudo × raw/canonicalの4条件を選べる。深度教師、欠損値マスク、損失、学習順、検証での重み選定とテスト指標は同条件の`main-only`に揃える。
- 角度MAE、信号クラス別precision・recall・F1、2～5 m深度RMSE、モデル容量を測る。実機処理時間とTFLite精度は学習後に別途評価する。パラメータ数から速度を推定して採否を決めない。

### 実行方法

このブランチの作業ツリーから実行する。CUDA、共有データ、`teacher-training`環境が必要。**学習開始は利用者が行う。**

```powershell
.\START_DEPTH_LIGHTWEIGHT_FINAL_CONV.cmd --verify
.\START_DEPTH_LIGHTWEIGHT_FINAL_CONV.cmd --condition gt/raw
.\START_DEPTH_LIGHTWEIGHT_FINAL_CONV.cmd --condition gt/raw pseudo/raw
.\START_DEPTH_LIGHTWEIGHT_FINAL_CONV.cmd
```

`--verify`は学習しない事前照合。引数なしは4条件すべて。結果はメイン作業ツリーの`.local/depth_lightweight_final_conv_v1/<条件>/`に保存する。同じ条件を再実行すると保存済みの進捗から再開する。

### 結果

**GT/rawのみ学習・評価完了。** seed 42／43／44は各100エポックを完了し、検証スコアで選ばれたepochは74／75／66。同条件の`main-only`と同じ自前test 1,074枚で評価した。以下は3 seed平均。

| 指標 | `main-only` | 最終段の一層だけ軽量化 | 差 |
| --- | ---: | ---: | ---: |
| パラメータ数 ↓ | 5,704,228 | 5,696,324 | −7,904（−0.14%） |
| 2中点角度MAE (°) ↓ | 13.534 | 13.745 | +0.211 |
| 短い中心線を除いた角度MAE (°) ↓ | 11.885 | 12.119 | +0.234 |
| 2～5 m画素深度RMSE (m) ↓ | 0.7453 | 0.7284 | −0.0170 |
| 全距離画素深度RMSE (m) ↓ | 2.7648 | 2.7550 | −0.0099 |
| 信号macro F1 ↑ | 0.9057 | 0.8941 | −0.0116 |
| Green precision / recall / F1 ↑ | 0.9268 / 0.7857 / 0.8487 | 0.9388 / 0.7302 / 0.8214 | +0.0120 / −0.0556 / −0.0273 |
| Red・No-Light→Green誤判定（3 seed合計）↓ | 8 | 6 | −2 |

近距離RMSEは3 seedすべて改善（対照0.7370／0.7519／0.7471 m、今回0.7321／0.7389／0.7141 m）。角度は12.607／14.185／13.810°から12.767／13.863／14.606°へ変化し、seed 44では悪化した。信号macro F1は全seedで低下した。100エポック分の各seedの履歴・重み、選定epochと評価用重みのSHA-256、testの分割・件数、ソースハッシュを確認した。[seed別比較](reports/depth_lightweight_final_conv_v1/gt_raw/comparison.csv)・[集計](reports/depth_lightweight_final_conv_v1/gt_raw/comparison.json)・[クラス別テスト結果](reports/depth_lightweight_final_conv_v1/gt_raw/test_results.csv)。他の3教師条件は未学習。入口距離誤差、TFLite精度・容量、実機速度は未評価。

### 考察

近距離深度は1.70 cm改善し、角度悪化は0.21°、信号macro F1の低下は0.0116に収まった。ただしGreen再現率は5.56ポイント低下した。赤・無点灯をGreenとする誤判定は減った一方、実際のGreenを見逃す例は増えており、用途に応じた採否判断が必要。重み数の削減は0.14%だけで、目的は高解像度層の演算削減である。TFLite変換後の精度と実機処理時間を測定するまで、スマホ向け軽量化の成功とは判断しない。

## English

### Purpose

Previous decoder-wide reductions harmed angle or signal quality. Test a more localized change in the second 3×3 convolution of the final high-resolution up-block `up4`, using the matched [`main-only` control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1). The hypothesis concerns computation on a relatively large feature map, not just parameter count.

### Method

- Keep EfficientNet-B0, the four-stage standard decoder, and signal, objectness, four-point and depth outputs. Omit bbox and camera-height heads and losses.
- Replace only `up4`'s second standard 3×3 convolution (32→32 channels) with a depthwise 3×3 followed by a pointwise 1×1 convolution. Preserve the first 3×3 in `up4`, the other stages, normalization, activations, skip connections, output shapes, and same-seed initialization of unchanged layers.
- Use the identical `final` split (3,727 train / 528 validation / 1,074 test), 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, and batch size 32. Support all GT/pseudo × raw/canonical conditions. Match the same-condition main-only teachers, missing-depth mask, losses, schedule, validation checkpoint selection, and test metrics.
- Compare angle MAE, class-wise signal precision/recall/F1, 2–5 m depth RMSE, and model size. Measure TFLite accuracy and device latency separately after training.

### Usage

Run the commands above from this branch's worktree. `--verify` checks prerequisites without training; no arguments select all four conditions. The user starts training manually. Outputs are stored under `.local/depth_lightweight_final_conv_v1/<condition>/` in the main checkout.

### Results

**GT/raw training and evaluation completed; the other three conditions remain untrained.** Seeds 42/43/44 completed 100 epochs each; validation selected epochs 74/75/66. On the same 1,074-image test, three-seed means changed from main-only to the candidate as follows: two-midpoint angle MAE **13.534→13.745°**, 2–5 m pixel depth RMSE **0.7453→0.7284 m**, all-range RMSE **2.7648→2.7550 m**, and signal macro F1 **0.9057→0.8941**. Green precision rose **0.9268→0.9388**, while recall fell **0.7857→0.7302**. False Green predictions from Red or No-Light totaled **8→6** across seeds. Parameters were **5,704,228→5,696,324** (−0.14%). All three seeds improved near-depth RMSE, but all three lost signal macro F1. Epoch records, selected and evaluation checkpoint hashes, test split and source hashes passed verification. See the [paired comparison](reports/depth_lightweight_final_conv_v1/gt_raw/comparison.csv) and [class-wise test results](reports/depth_lightweight_final_conv_v1/gt_raw/test_results.csv). Entrance-distance error, TFLite behavior and phone speed remain unmeasured.

### Discussion

Near-depth RMSE improved by 1.70 cm, while angle MAE worsened by 0.21° and macro F1 by 0.0116. Fewer Red/No-Light images were misclassified as Green, but more true Green images were missed. This trade-off needs a use-specific decision. Parameter reduction is only 0.14%; the intended benefit is fewer operations on a high-resolution feature map. Adoption depends on full-test TFLite accuracy and measured device latency.
