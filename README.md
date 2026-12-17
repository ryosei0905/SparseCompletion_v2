# 入力色空間の比較 / RGB versus HSV input

[日本語](#日本語) | [English](#english)

## 日本語

### 目的

入力をRGBからHSVに変えると、2〜5 mの画素深度と横断歩道入口の距離推定にどのような変化が出るかを調べます。同時に、歩行者用信号のクラス別適合率・再現率・F1と、横断歩道の2中点から求めた角度MAEを確認します。

### 方法

- 対照は [補助タスク検証ブランチ](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) の bbox・高さなし `main-only` です。学習済みRGBモデルを深度教師・点順・seedごとに対応させて再利用します。起動時にデータ分割・学習条件・基準のソース・選定重みを照合します。
- 入力画像を既存と同じ手順で横256×縦512のRGBに整え、HSV条件ではその直後に色相・彩度・明度へ変換します。色相は1周を `[0, 1)`、彩度と明度は `[0, 1]` で表し、無彩色の色相は0です。学習・検証・テストで同じ変換を使います。
- データは `final` の学習3,727枚、検証528枚、テスト1,074枚です。元の深度欠損マスク、EfficientNet-B0の事前学習重み、深度デコーダー、4点・信号・横断歩道有無のヘッド、損失と学習順は対照と同じです。ImVisibleや画像拡張は使いません。
- 各条件100エポック、seed 42・43・44、FP32、バッチ32枚です。学習開始から5エポックは深度を学びます。共通の基準値に対する2中点角度MAE・2〜5 m深度RMSE・信号macro F1の平均相対改善スコアで、検証セットの6〜100エポックから重みを選びます。擬似深度は対象条件の学習に使用し、評価時は両モデルともセンサ深度を正解とします。
- テストでは深度の全体・距離帯別RMSE、信号の各クラス指標、2中点角度MAE、正解の中心線長が32 px以上の部分集合の角度MAEを出力します。入口の補足評価では、アノテーションの手前側2点の中点を中心とする最大9×9画素で、予測深度と有効なセンサ深度の中央値を比較します。センサ側の距離が2 m以上5 m未満の対象に対してMAEとP90を算出し、対象数と算出できた件数を記録します。この補足指標は重み選定に使用しません。

### 学習手順

PowerShellでこのブランチの作業フォルダを開き、既存のCUDA対応 `teacher-training` 環境と[共有データ](DATA_LAYOUT_JA.md)を使います。`SPARSECOMPLETION_PYTHON`、`SPARSECOMPLETION_CACHE`、`--data-root` で環境やデータの場所を指定できます。元リポジトリの `.local/auxiliary_task_ablation_v1/main-only/` に選定済みRGB重み、参照用の `.local/final_baseline_gt_raw_100_fp32/`、擬似深度条件では `.local/final_import_grid_100_fp32/` の教師データが必要です。

```powershell
.\START_INPUT_HSV.cmd --verify
.\START_INPUT_HSV.cmd --condition gt/raw
.\START_INPUT_HSV.cmd --condition gt/raw pseudo/raw
.\START_INPUT_HSV.cmd
```

`--verify` は確認のみです。条件を一つ指定すると3学習、二つ指定すると6学習、引数なしでは全4条件で12学習を順に実行します。個別指定には `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` を使えます。

出力先は元リポジトリの `.local/input_color_space_hsv_v1/<条件>/` です。エポックごとの重みと検証結果、選定重み、再開用状態、`test_results.csv`、`comparison.csv`、`comparison.json` を保存します。比較表の差分はHSVからRGBを引いた値です。同じ設定で再実行すると、保存済みのエポックから再開し、完了条件は再利用します。

### 結果

`GT/raw` は seed 42・43・44の各100エポックを完了しました。以下は同条件のRGB `main-only` とHSVを、自前の `final` テスト1,074枚で比較した3 seed平均です。検証スコアで選んだRGBの重みは72・69・79エポック、HSVは65・62・70エポックです。他の3条件のHSVテスト結果は未取得です。

学習実装は `de73eaa`、RGB対照は `57c0167` です。選定重みのハッシュを照合し、6本をCUDAで再評価して保存済みの指標、各指標の対象数、信号の混同行列と一致することを確認しました。

| 指標 | RGB | HSV | 差（HSV−RGB） |
| --- | ---: | ---: | ---: |
| 2〜5 mの画素深度RMSE ↓ | 0.7453 m | 0.7705 m | +0.0252 m |
| 全距離の画素深度RMSE ↓ | 2.7648 m | 2.8597 m | +0.0949 m |
| 2〜5 mの正解入口位置でのMAE ↓ | 0.7424 m | 0.7495 m | +0.0071 m |
| 2〜5 mの正解入口位置でのP90 ↓ | 1.8174 m | 1.8930 m | +0.0756 m |
| 2中点角度MAE ↓ | 13.534° | 15.807° | +2.273° |
| 2中点角度MAE（正解線長32 px以上）↓ | 11.885° | 13.844° | +1.959° |
| 信号macro F1 ↑ | 0.9057 | 0.7004 | −0.2053 |
| 信号正解率 ↑ | 97.49% | 93.70% | −3.79ポイント |

画素の2〜5 m RMSEは、有効なセンサ深度がその範囲にある1,070枚で画像単位のRMSEを平均した値です。入口の距離誤差は、同じ正解入口227箇所で集計しています。角度の対象は全786物体、32 px以上は718物体です。

| 信号クラス（枚数） | 適合率 RGB → HSV | 再現率 RGB → HSV | F1 RGB → HSV |
| --- | ---: | ---: | ---: |
| No-Light（951） | 0.9800 → 0.9694 | 0.9951 → 0.9877 | 0.9875 → 0.9785 |
| Green（42） | 0.9268 → 0.5042 | 0.7857 → 0.4683 | 0.8487 → 0.4706 |
| Red（81） | 0.9320 → 0.7439 | 0.8354 → 0.5844 | 0.8809 → 0.6520 |

| Seed | 2〜5 m画素RMSEの差 (m) | 正解入口位置MAEの差 (m) | 2中点角度MAEの差 (°) | 信号macro F1の差 |
| --- | ---: | ---: | ---: | ---: |
| 42 | +0.0202 | +0.0559 | +4.162 | −0.2036 |
| 43 | +0.0184 | +0.0405 | +0.993 | −0.2040 |
| 44 | +0.0369 | −0.0750 | +1.663 | −0.2084 |

[seed別の比較CSV](reports/input_color_space_hsv/gt_raw/comparison.csv) · [集計JSON](reports/input_color_space_hsv/gt_raw/comparison.json)

### 考察

今回の入力置換は採用せず、RGBを維持します。2〜5 mの画素深度・角度・信号macro F1は全seedで悪化しました。正解入口での深度MAEは平均差が約0.7 cmと小さく、改善は1 seedでした。角度の悪化は32 px以上の中心線にも残りました。

信号ではGreenとRedの取り違えが増えました。seed平均で、GreenをRedと判定した枚数は42枚中2.0→12.7枚、RedをGreenと判定した枚数は81枚中1.0→13.7枚です。同じRGB事前学習重みに別のチャネル表現を入力したことや、色相の赤付近で値が1から0に折り返すことは原因候補です。今回の実験から、それぞれの寄与は特定できません。判断は `GT/raw` のRGB→HSV全面置換に限ります。

## English

### Purpose

Test whether changing model inputs from RGB to HSV improves pixel depth at 2–5 m and estimated distance at the annotated crosswalk entrance. Track class-wise signal precision, recall, and F1, and crosswalk midpoint-derived angle MAE.

### Method

- Use the saved RGB [main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) without bbox and camera height, matched by depth target, keypoint order, and seed. Preflight verifies the split, saved training protocol, source revision, and selected weights.
- Convert the existing 256×512 RGB input to HSV immediately after resizing and scaling. Hue uses one normalized turn in `[0, 1)`; saturation and value use `[0, 1]`. Achromatic pixels use zero hue. Apply the same transform to training, validation, and test images.
- Use the same 3,727/528/1,074 train/validation/test images from `final`, original depth masks, pretrained EfficientNet-B0 initialization, decoder, heads, losses, and schedule. No ImVisible or image augmentation is included. Each condition runs for 100 epochs in FP32 with batch size 32 and seeds 42, 43, and 44. The first five epochs warm up depth. Select validation weights from epochs 6–100 using the common reference and mean relative improvement in midpoint-angle MAE, 2–5 m depth RMSE, and signal macro F1. Both arms are evaluated against sensor depth.
- Report total and distance-binned depth RMSE, signal metrics, and angle MAE overall and for annotated centerlines of at least 32 px. Report entrance MAE and P90 on entrances whose sensor patch median lies in `[2, 5) m`. Compare medians in the same patch of up to 9×9 pixels at the annotated near-edge midpoint, applying the sensor mask to the targets. Report target and evaluated counts. This additional diagnostic is computed after checkpoint selection.

### How to run

Open this branch's working directory in PowerShell. Use the existing CUDA-enabled training environment, shared `final` dataset, selected control weights, and imported validation reference. Pseudo conditions use the same cached teachers. See the [commands above](#学習手順) for verification and execution. The launcher accepts one or more `--condition` values, and defaults to all four conditions sequentially for 12 training runs. Matching completed results are reused. Checkpoints, test results, and paired differences (HSV minus RGB) are saved in the main checkout under `.local/input_color_space_hsv_v1/<condition>/`.

### Results

`GT/raw` completed 100 epochs for seeds 42, 43, and 44. The validation-selected epochs were 72, 69, and 79 for RGB and 65, 62, and 70 for HSV. The tables above report three-seed means and paired differences on the same 1,074 `final` test images. The other three HSV conditions have no recorded test results.

The training implementation was `de73eaa`, with RGB control revision `57c0167`. All six selected checkpoints passed hash verification and CUDA reevaluation reproduced the saved metrics, evaluation counts, and signal confusion matrices.

| Metric | RGB | HSV |
| --- | ---: | ---: |
| 2–5 m pixel RMSE (1,070 images) | 0.7453 m | 0.7705 m |
| All-range pixel RMSE | 2.7648 m | 2.8597 m |
| 2–5 m MAE at the annotated entrance (227 locations) | 0.7424 m | 0.7495 m |
| 2–5 m P90 at the annotated entrance | 1.8174 m | 1.8930 m |
| Midpoint-derived angle MAE (786 objects) | 13.534° | 15.807° |
| Angle MAE on centerlines at least 32 px (718 objects) | 11.885° | 13.844° |
| Signal macro F1 | 0.9057 | 0.7004 |
| Green F1 | 0.8487 | 0.4706 |
| Red F1 | 0.8809 | 0.6520 |

[Paired CSV by seed](reports/input_color_space_hsv/gt_raw/comparison.csv) · [Summary JSON](reports/input_color_space_hsv/gt_raw/comparison.json)

### Discussion

Retain RGB for this model. HSV increased 2–5 m pixel RMSE and angle error and lowered signal macro F1 in every paired seed. Entrance MAE at the annotated location improved in one seed and increased by about 0.7 cm on average. The angle regression persisted among centerlines of at least 32 px.

Green-to-Red and Red-to-Green errors increased. Across seeds, their mean counts rose from 2.0 to 12.7 of 42 Green images and from 1.0 to 13.7 of 81 Red images. The mismatch between RGB-pretrained filters and HSV inputs and the hue discontinuity near red are plausible explanations. This experiment does not isolate their contributions or evaluate feeding HSV features only to the depth decoder.
