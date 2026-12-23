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

**GT/rawのみ学習・評価完了。** seed 42／43／44は各100エポックを完了し、検証スコアによる選定epochは62／47／80。同条件の`main-only`と同じ自前test 1,074枚で評価した。以下は3 seedの平均。

| 指標 | `main-only` | V1（前半） | V2（後半） |
| --- | ---: | ---: | ---: |
| 2中点角度MAE (°) ↓ | 13.534 | 13.722 | 15.070 |
| 短い中心線を除いた角度MAE (°) ↓ | 11.885 | 12.170 | 13.675 |
| 2～5 m画素深度RMSE (m) ↓ | 0.7453 | 0.7277 | **0.7138** |
| 全距離画素深度RMSE (m) ↓ | **2.7648** | 2.7763 | 2.8261 |
| 信号macro F1 ↑ | **0.9057** | 0.8874 | 0.8974 |
| Green precision / recall / F1 ↑ | 0.9268 / **0.7857** / **0.8487** | 0.9050 / 0.7460 / 0.8174 | **0.9282** / 0.7143 / 0.8070 |

各seedの2～5 m RMSEは対照の0.7370／0.7519／0.7471 mから0.7262／0.6953／0.7199 mへ改善した。一方、角度MAEは12.607／14.185／13.810°から13.975／17.725／13.510°へ変化し、seed 43で大きく悪化した。信号macro F1は0.9039／0.9025／0.9107から0.8956／0.9037／0.8930へ変化。赤または無点灯をGreenと誤判定した件数は3 seed合計で対照8件、V1 10件、V2 7件。

100エポック分の履歴・重みが各seedにあり、選定epochの重みと評価用重みのSHA-256、テストの分割・件数、実装のソースハッシュを照合した。[seed別の対照比較](reports/depth_dilated_decoder_v2/gt_raw/comparison.csv)・[集計JSON](reports/depth_dilated_decoder_v2/gt_raw/comparison.json)・[テスト結果](reports/depth_dilated_decoder_v2/gt_raw/test_results.csv)。他の3条件、TFLite、スマートフォン速度は未評価。入口距離誤差は、この実験の保存済み評価に含まれない。

### 考察

V2はV1より近距離RMSEをさらに1.39 cm改善し、対照より3.16 cm改善した。ただし全距離RMSE、2中点角度、Green再現率は対照より悪く、3タスクを同時に重視する採用候補にはしない。深度デコーダーの変更が共有エンコーダーを通じて別タスクに影響した可能性はあるが、今回の比較だけで原因は確定できない。入口距離の改善も未確認であり、画素深度RMSEから推定しない。重み数は減らないため、軽量化や高速化は主張しない。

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

**GT/raw is trained and evaluated; the other three conditions are pending.** Seeds 42/43/44 completed 100 epochs each, with validation selecting epochs 62/47/80. On the same 1,074-image test, three-seed means for main-only / V1 coarse-stage dilation / V2 later-stage dilation were: two-midpoint angle MAE **13.534 / 13.722 / 15.070°**, 2–5 m pixel-depth RMSE **0.7453 / 0.7277 / 0.7138 m**, all-range depth RMSE **2.7648 / 2.7763 / 2.8261 m**, and signal macro F1 **0.9057 / 0.8874 / 0.8974**. Green recall was **0.7857 / 0.7460 / 0.7143**. Near-depth RMSE improved in all three V2 seeds, while angle MAE regressed substantially in seed 43. Selected checkpoints, evaluation weights, split sizes and source hashes were verified. [Paired results](reports/depth_dilated_decoder_v2/gt_raw/comparison.csv) and [test metrics](reports/depth_dilated_decoder_v2/gt_raw/test_results.csv) are recorded. Entrance-distance error, TFLite behavior and phone latency remain unmeasured.

### Discussion

Later-stage dilation improved 2–5 m pixel RMSE by 3.16 cm relative to main-only and by 1.39 cm relative to V1. However, angle MAE, all-range RMSE and Green recall worsened against main-only. This is not a suitable three-task candidate on the measured evidence. The experiment does not establish a mechanism or an entrance-distance benefit. Dilation does not reduce parameter count, so no size or speed gain is claimed.
