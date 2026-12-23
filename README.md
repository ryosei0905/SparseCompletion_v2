# 深度デコーダー後半の拡張畳み込み / Later-stage dilated depth decoder

Branch: `2026-12-22-depth-dilated-decoder-v2`

## 日本語

### 目的

深度デコーダーの高解像度側で参照範囲を広げると、2～5 mの深度と横断歩道入口の距離が改善するか調べる。[V1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-dilated-decoder-v1)は前半の`up1`・`up2`を変更した。本実験は後半の`up3`・`up4`を変更する。同条件の[`main-only`基準モデル](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)を主対照とする。

### 方法

- EfficientNet-B0と従来型4段深度デコーダーを使う。`up3`・`up4`にある最初の3×3畳み込みのみ`dilation=2, padding=2`とする。`up1`・`up2`と各段2つ目の畳み込みは`dilation=1`。全層の`stride=1`、スキップ接続、出力サイズ、重み形状を維持する。
- 信号状態、横断歩道4点、物体有無、深度を同時に学習する。bboxとカメラ高さは出力・損失ともに含めない。画像拡張、外部信号データ、角度補助損失、深度欠損マスクなどは基準モデルから変更しない。
- 共有`final`の同じ分割（train 3,727、valid 528、test 1,074枚）を使う。各条件は100エポック、seed 42・43・44、FP32（TF32無効）、自前画像32枚／更新。`GT/pseudo × raw/canonical`の4条件を選択できる。
- 保存済みの同条件`main-only`のデータ、設定、選定重みとテスト記録を照合する。重みは従来と同じ検証スコアで選び、テストで選定しない。各seedで対照との差を計算する。主指標は2中点角度MAE、信号macro F1、2～5 mの深度RMSE。入口距離の評価は、記録に値がある場合だけ報告する。

### 実行方法

このブランチの作業ツリーから実行する。CUDA、共有データ、`teacher-training`環境が必要。起動ファイルがメイン作業ツリーの`.local`を参照し、新しい記録を`.local/depth_dilated_decoder_v2/<条件>/`に保存する。**学習開始は利用者が行う。**

```powershell
.\START_DEPTH_DILATED_DECODER.cmd --verify --condition gt/raw
.\START_DEPTH_DILATED_DECODER.cmd --condition gt/raw
.\START_DEPTH_DILATED_DECODER.cmd --condition gt/raw pseudo/raw
.\START_DEPTH_DILATED_DECODER.cmd   # 4条件すべて
```

`--verify`は事前確認のみを行い、学習しない。同じ条件を再実行すると保存済みの進捗から再開する。Pythonを変える場合は`SPARSECOMPLETION_PYTHON`、データの場所を変える場合は`--data-root`を指定する。

### 結果

未学習。V1の結果はこの構成の結果ではない。TFLite容量・実機速度も未測定。

### 考察

高解像度側のdilationは入口周辺の文脈を増やす可能性がある一方、細い物体の境界をぼかす可能性もある。重み数は減らないため、速度や容量の改善は測定前に主張しない。

## English

### Purpose

Test whether a wider receptive field in the later, higher-resolution depth-decoder stages improves 2–5 m depth and crosswalk-entrance distance. [V1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-22-depth-dilated-decoder-v1) changed `up1`/`up2`; this experiment changes `up3`/`up4`. The matched [`main-only` model](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) is the primary control.

### Method

- Keep EfficientNet-B0 and the original four-stage decoder. Set `dilation=2, padding=2` only on the first 3×3 convolution in `up3` and `up4`. Keep `up1`/`up2` and the second convolution in every block at dilation 1. Preserve stride 1, skip connections, output shapes, and parameter shapes.
- Train signal state, four crosswalk points, objectness, and depth together. Omit bbox and camera-height heads and losses. Preserve main-only data, augmentation, depth-missing mask, losses, schedule, and checkpoint-selection score.
- Use the same `final` split (3,727 train / 528 validation / 1,074 test), 100 epochs per condition, seeds 42/43/44, FP32 with TF32 disabled, and batch size 32. Allow all `GT/pseudo × raw/canonical` conditions.
- Verify the saved same-condition main-only protocol and checkpoints. Select checkpoints on validation only, then calculate paired test differences by seed. Primary metrics are two-midpoint angle MAE, signal macro F1, and 2–5 m depth RMSE. Report entrance-distance error only when recorded.

### Usage

Run the commands above from this branch's worktree. `--verify` checks prerequisites without training. The user starts training manually. Results go to `.local/depth_dilated_decoder_v2/<condition>/` in the main checkout.

### Results

Not trained. V1 results do not represent this architecture. TFLite size and phone latency are unmeasured.

### Discussion

Later-stage dilation may use more context near an entrance, but may blur fine boundaries. It does not reduce parameter count; speed and accuracy benefits need measurement.
