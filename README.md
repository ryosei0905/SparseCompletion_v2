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

未学習。事前確認ではパラメータ数は`main-only` 5,704,228、今回 5,696,324（0.14%減）。変更した畳み込み単体は9,216→1,312パラメータ。実際の推論時間、TFLite容量・精度、3タスクの精度は未評価。

### 考察

パラメータ数の削減は小さいが、高解像度側で各画素に適用される演算を減らす狙いである。信号・角度・深度の精度を維持できるか、実機で速くなるかは、今後の測定で判断する。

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

Not trained. Verified parameter count: main-only 5,704,228; candidate 5,696,324 (0.14% fewer). The changed convolution alone has 9,216 versus 1,312 parameters. TFLite behavior, phone latency and task accuracy remain unmeasured.

### Discussion

The parameter saving is small, but the replacement targets computation on a relatively high-resolution feature map. Accuracy and real device latency must be measured before adoption.
