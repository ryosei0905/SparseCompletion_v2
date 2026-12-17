# 深度デコーダーへの彩度・明度の追加 / Saturation and value for depth

[日本語](#日本語) | [English](#english)

## 日本語

### 目的

近距離の単眼深度推定に、入力画像の彩度・明度が役立つかを調べます。[RGBをHSVに置き換えた実験](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-input-color-space-hsv-v1#結果)では、2〜5 mの画素RMSEと角度MAEが増え、信号macro F1も下がりました。この実験では、RGBを共有エンコーダーに入力し、彩度・明度を深度デコーダーに追加します。

### 方法

- [補助タスク検証ブランチ](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) の bbox・カメラ高さなし `main-only` を対照とします。深度教師、4点の点順、seedが一致する学習済みRGB重みを再利用します。
- 元のRGB画像（横256×縦512、値域0〜1）から画素ごとにHSVの彩度S・明度Vを算出します。色相Hは使いません。S・Vを縦256×横128に双線形補間し、1×1畳み込みで2チャネルから32チャネルに変換します。その出力を、最後のデコーダー特徴に加えて深度を推定します。
- 追加する学習パラメータは64個で、すべてゼロから学習を始めます。開始時のRGBモデルの出力と初期重みは再現されます。信号、キーポイント、横断歩道の有無の各ヘッドは、共有RGBエンコーダーの最終特徴を従来どおり使います。
- データは `final` の学習3,727枚、検証528枚、テスト1,074枚です。EfficientNet-B0の事前学習重み、既存の深度欠損マスク、損失、学習順を維持します。各条件100エポック・seed 42、43、44・FP32・バッチ32枚です。6〜100エポックの重みは従来どおり、検証セットの2中点角度MAE、2〜5 mの画素深度RMSE、信号macro F1の平均相対改善で選定します。
- テストでは2〜5 mの画素深度RMSE、正解の入口位置での深度MAEとP90、2中点角度MAE、信号のクラス別適合率・再現率・F1を比較します。入口では最大9×9画素の予測深度と有効なセンサ深度の中央値を比較します。入口評価は重み選定に使いません。

### 学習手順

CUDA対応の既存 `teacher-training` 環境と[共有データ](DATA_LAYOUT_JA.md)を使います。このブランチの作業フォルダでPowerShellを開いてください。`--verify` はデータ、対照、重み選定基準を照合します。

```powershell
.\START_DEPTH_HSV_FUSION.cmd --verify
.\START_DEPTH_HSV_FUSION.cmd --condition gt/raw
.\START_DEPTH_HSV_FUSION.cmd --condition gt/raw pseudo/raw
.\START_DEPTH_HSV_FUSION.cmd
```

指定できる条件は `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` です。1条件の指定で3学習、引数なしでは4条件を順に実行し、計12学習です。出力は共有するリポジトリの `.local/depth_hsv_fusion_v1/<条件>/` に保存します。各エポックの重み、検証履歴、選定重み、テスト結果、RGB対照との差分（`comparison.csv`、`comparison.json`）が生成されます。

対照の選定重みは `.local/auxiliary_task_ablation_v1/main-only/`、共通の重み選定基準は `.local/final_baseline_gt_raw_100_fp32/`、擬似深度は `.local/final_import_grid_100_fp32/` を参照します。

### TFLite変換

学習後は既存の [TFLite変換手順](TFLITE_EXPORT.md) でFP32・FP16を作れます。作業ツリーから実行する場合は `--local` に共有するリポジトリの `.local` を指定します。モデルの入力は横256×縦512のRGB画像1枚で、S・Vの計算もモデル内に含まれます。

```powershell
$repo = Split-Path -Parent (git rev-parse --path-format=absolute --git-common-dir)
.\START_TFLITE.cmd --local (Join-Path $repo '.local') --condition gt/raw
```

### 結果

`GT/raw` を seed 42・43・44で各100エポック学習し、同条件のRGB `main-only` と自前の `final` テスト1,074枚で比較しました。検証スコアで選んだエポックは、RGBが72・69・79、S・V追加が54・78・76です。学習実装は `96b9a28`、RGB対照は `57c0167` です。他の3条件は本学習結果未取得です。

| 指標（3 seed平均） | RGB | RGB＋S・V | 差（追加後−RGB） |
| --- | ---: | ---: | ---: |
| 2〜5 mの画素RMSE ↓ | 0.7453 m | 0.7241 m | −0.0212 m |
| 全距離の画素RMSE ↓ | 2.7648 m | 2.7792 m | +0.0143 m |
| 2〜5 mの正解入口位置での深度MAE ↓ | 0.7424 m | 0.8105 m | +0.0681 m |
| 2〜5 mの正解入口位置での深度P90 ↓ | 1.8174 m | 1.9361 m | +0.1187 m |
| 2中点角度MAE ↓ | 13.534° | 14.333° | +0.799° |
| 2中点角度MAE（中心線長32 px以上）↓ | 11.885° | 12.754° | +0.870° |
| 信号macro F1 ↑ | 0.9057 | 0.8893 | −0.0163 |
| 信号正解率 ↑ | 97.49% | 97.11% | −0.37ポイント |

2〜5 mの画素RMSEは該当する有効センサ深度を持つ1,070枚の画像ごとのRMSEを平均した値です。入口指標は、アノテーション上の同一入口227箇所で計算しています。角度の対象は786物体、中心線長32 px以上は718物体です。

| 信号クラス（枚数） | 適合率 RGB → RGB＋S・V | 再現率 RGB → RGB＋S・V | F1 RGB → RGB＋S・V |
| --- | ---: | ---: | ---: |
| No-Light（951） | 0.9800 → 0.9766 | 0.9951 → 0.9954 | 0.9875 → 0.9859 |
| Green（42） | 0.9268 → 0.9393 | 0.7857 → 0.7381 | 0.8487 → 0.8263 |
| Red（81） | 0.9320 → 0.9125 | 0.8354 → 0.8066 | 0.8809 → 0.8558 |

| Seed | 2〜5 m画素RMSEの差 (m) | 入口MAEの差 (m) | 2中点角度MAEの差 (°) | 信号macro F1の差 |
| --- | ---: | ---: | ---: | ---: |
| 42 | −0.0112 | +0.1881 | +2.615 | −0.0213 |
| 43 | −0.0345 | +0.0660 | −0.591 | +0.0088 |
| 44 | −0.0179 | −0.0499 | +0.374 | −0.0365 |

[seed別の比較CSV](reports/depth_hsv_fusion/gt_raw/comparison.csv) · [集計JSON](reports/depth_hsv_fusion/gt_raw/comparison.json)

選定重み6本のハッシュを照合し、CUDAでテストを再実行しました。保存済みの指標、評価対象数、信号の混同行列と一致しました。

一時重みによるFP32・FP16のTFLite変換と検証画像3枚での推論を実装時に確認しました。本学習の重みでのTFLite精度と端末処理時間は未計測です。

### 考察

2〜5 mの画素RMSEは3 seedすべてで改善し、平均で2.1 cm下がりました。同距離帯の入口MAEは2 seedで悪化し、平均で6.8 cm増えました。近距離の画素全体と、入口周辺の局所深度で結果が分かれています。青の適合率は上がりましたが、再現率は4.76ポイント低下しました。角度MAEと信号macro F1もそれぞれ2 seedで悪化したため、入口距離・角度・信号を合わせて重視する現行構成ではRGBを維持します。

## English

### Purpose

Test whether image saturation and value help near-range monocular depth estimation. [Feeding HSV to the entire model](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-input-color-space-hsv-v1#results) worsened 2–5 m pixel RMSE, angle MAE, and signal macro F1. Here the shared encoder still takes RGB, and the depth decoder receives S and V.

### Method

Use the saved bbox- and height-free RGB [main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1), matched by depth supervision, point order, and seed. Compute saturation and value from the normalized 256×512 RGB image, bilinearly align the two maps to the last 128×256 decoder feature map, and add the result of a bias-free 1×1 convolution with 32 output channels. The 64 added weights start at zero, reproducing the initial RGB model's predictions.

Use the same `final` split (3,727 train, 528 validation, 1,074 test), EfficientNet-B0 initialization, depth mask, losses, and task schedule. Run 100 epochs in FP32 with batch size 32 and seeds 42, 43, and 44. Select weights over epochs 6–100 using the existing validation score. Compare 2–5 m pixel RMSE, depth MAE and P90 at annotated entrances, midpoint-derived angle MAE, and class-wise signal precision, recall, and F1.

### How to run

Use [the commands above](#学習手順) from the worktree. The launcher supports all four GT/pseudo × raw/canonical conditions and can run multiple in one invocation. Without arguments it runs all four sequentially. It saves checkpoints and paired reports under `.local/depth_hsv_fusion_v1/<condition>/` in the shared checkout. After training, use [the existing FP32/FP16 exporter](#tflite変換). Both formats take one RGB image and compute S and V inside the graph.

### Results

`GT/raw` completed 100 epochs for seeds 42, 43, and 44. Validation selected RGB checkpoints at epochs 72, 69, and 79 and RGB+S/V checkpoints at epochs 54, 78, and 76. The three-seed means below use the same 1,074-image `final` test split. Test results for the other three conditions are pending.

| Metric | RGB | RGB+S/V |
| --- | ---: | ---: |
| 2–5 m pixel RMSE (1,070 images) | 0.7453 m | 0.7241 m |
| All-range pixel RMSE | 2.7648 m | 2.7792 m |
| 2–5 m depth MAE at annotated entrances (227 locations) | 0.7424 m | 0.8105 m |
| 2–5 m depth P90 at annotated entrances | 1.8174 m | 1.9361 m |
| Midpoint-derived angle MAE | 13.534° | 14.333° |
| Signal macro F1 | 0.9057 | 0.8893 |
| Green F1 | 0.8487 | 0.8263 |
| Red F1 | 0.8809 | 0.8558 |

[Paired CSV by seed](reports/depth_hsv_fusion/gt_raw/comparison.csv) · [Summary JSON](reports/depth_hsv_fusion/gt_raw/comparison.json)

All six selected checkpoints passed hash verification. CUDA reevaluation reproduced the saved metrics, evaluation counts, and signal confusion matrices.

FP32 and FP16 TFLite conversion was tested with a temporary checkpoint and three validation images. Trained TFLite accuracy and phone latency remain unmeasured.

### Discussion

Near-range pixel RMSE improved in all three seeds by 2.1 cm on average, while entrance MAE increased by 6.8 cm on average and worsened in two seeds. Green precision improved, with a 4.76-point drop in recall. Angle MAE and signal macro F1 each regressed in two seeds. Retain RGB when prioritizing the combined performance on entrance depth, angle, and signal recognition.
