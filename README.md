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

全4条件の事前照合、単体テスト3件、実画像でのCUDA更新1回・検証・重みの再読み込みを確認しました。本学習後に3 seedの結果を記載します。

### 考察

RGB向けに事前学習した同じ重みから出発するため、この実験は既存モデルにHSV入力を適用する効果を測ります。彩度と明度を分ける仮説と、色相の赤付近に循環の境界があることの影響は、近距離深度と信号のクラス別指標を合わせて判断します。HSVの重みをアプリで使う場合も、学習と同じ色空間変換が必要です。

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

Preflight passed for all four conditions. Three unit tests and a real-image smoke test covering one CUDA update, validation, and checkpoint reload passed. Three-seed results are pending full training.

### Discussion

This experiment evaluates HSV with the same RGB-pretrained initialization used by the current model. The depth results and class-wise signal scores will show how this practical input change affects both tasks, including red signals near the hue discontinuity. Deployment of HSV-trained weights requires equivalent input conversion in the mobile preprocessing path.
