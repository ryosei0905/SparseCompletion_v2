# 横断歩道入口距離の直接回帰 / Direct entrance-distance regression

## 目的

[補助タスク比較の main-only](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)を対照に、画像全体の深度デコーダーを入口距離の回帰ヘッドに置き換えた場合の精度とモデル規模を比較する。距離はデータセットの深度センサと同じ定義のメートル値。画素単位の深度が必要な用途には、画像全体の深度を出す対照モデルを使う。

## 方法

- **モデル**　EfficientNet-B0、横断歩道の有無、4点キーポイント、信号3クラスの出力を使う。bbox・カメラ高さなし。回帰版はU-Net型の深度デコーダーを外し、エンコーダー中間段の入口付近の特徴と最終段の全体特徴、入口位置を、小さな全結合ヘッドに渡す。横断歩道候補ごとに距離を1つ出す。角度の算出には従来の4点を使う。
- **教師**　ラベルの `start-point2` と `start-point3` の中点の最大9×9画素で、0.5 m以上20 m未満の有効深度が10画素以上ある場合の中央値。GTは元のセンサ深度と `main-only` のマスク、Pseudoは既存の訓練用擬似深度を使う。欠損した教師は回帰損失の対象から外す。学習は有効な距離帯全体に等重みのSmooth L1（beta 0.5 m）を使い、2〜5 mは主評価帯として別集計する。
- **学習時の特徴位置**　深度先行の最初の5エポックは正解入口位置を使う。6〜20エポックにかけて、予測位置が正解から8画素以内のときに、特徴を読む位置を正解から予測へ段階的に移す。離れた位置の特徴には正解入口までの距離を教えず、正解位置に戻す。距離損失は点の位置に直接逆伝播させない。検証・テスト・推論で特徴を読む位置は予測4点から求める。
- **点順**　rawでは意味付きの手前2点を使う。canonicalでは正解距離の作成には元の手前2点を使い、推論時の位置はBL・BRの中点で近似する。canonicalの距離推論に正解の点順は与えない。角度の比較では両モデルに同じ名前付き点への対応を使い、canonicalの下側2点が元の手前2点と一致した件数も記録する。入口距離を優先するため、最初の検証にはGT/rawを推奨する。
- **共通条件**　元の `main-only` の `final` と同じデータ分割（3,727／528／1,074枚）、100エポック、seed 42／43／44、FP32、バッチ32、深度先行5エポック、AdamWとOneCycleLR。対照モデルは保存済みの重みを使う。
- **選定と評価**　画像全体の深度RMSEを、両モデルで計算できる2〜5 mの入口距離RMSEに置き換え、2中点角度MAEと信号macro F1を加えた従来と同形式の相対スコアで検証セットの重みを選ぶ。基準値は対照100エポック目の3 seed平均。seedごとに、対照の保存済み採用エポックと100エポック目の同じ候補から、両モデルを個別に選び直す。テストでは同じアノテーション済み候補について、入口距離MAE・RMSE・P90と有効件数、角度、各信号クラスのprecision・recall・F1を比較する。実際の案内での横断歩道選択は別の評価となる。

## 学習手順 / Usage

このブランチのチェックアウトでPowerShellを開く。

```powershell
.\START_ENTRANCE_REGRESSION.cmd --verify --condition all
.\START_ENTRANCE_REGRESSION.cmd --condition gt/raw
.\START_ENTRANCE_REGRESSION.cmd --condition gt/raw pseudo/raw
.\START_ENTRANCE_REGRESSION.cmd --condition all
```

引数なしはGT/raw。4条件を個別または複数指定できる。1条件で新規3 seed、全条件で新規12試行。エポックごとに重みを保存し、中断後は同じコマンドで再開する。結果は共有チェックアウトの `.local/entrance_distance_regression_v1/<条件>/` に保存される。`comparison.csv` がseedごとの対照と回帰版の比較、`comparison.json` が平均と選定情報、`test_results.csv` が回帰版の評価詳細。

## 結果

4条件で保存済み対照とデータの照合に成功した。実データの短いCUDAスモークで4条件のモデル更新と入口距離の共通評価を確認し、GT/rawの小規模スモークでは検証選定からテスト比較表の出力まで検証した。パラメータ数は対照5,704,228、回帰版3,710,884（34.9%減）。本学習のテスト結果とTFLiteでの容量・推論時間は実測待ち。

## 考察

入口距離を1つ直接出すことで、距離マップの生成を省ける。回帰精度を評価するときは入口のMAE・P90と件数を併記し、角度と信号識別の変化も確認する。画像全体の深度RMSEは保存済みの対照を参照できる。回帰版の画素単位深度は評価対象外。

## Purpose

Compare direct entrance-distance regression against dense [main-only](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1). The output is one sensor-defined distance in metres per crossing slot.

## Method

Keep EfficientNet-B0, crosswalk presence, four keypoints and three signal classes. The candidate replaces the U-Net-like dense decoder with a small head using local encoder features, global features and the entrance position. It learns the median metric depth near the named near-edge midpoint. In training, eligible predicted centers within eight pixels are introduced gradually after the five depth-only epochs. Inference uses predicted keypoints only. Canonical inference approximates the entrance with the bottom pair and reports how often that pair corresponds to the named near edge.

Use the same data split, optimiser, 100 epochs, FP32, batch size 32 and seeds 42, 43 and 44. For both models, select checkpoints on validation using two-point angle MAE, 2–5 m entrance RMSE, and signal macro F1. Each seed has the same available epoch candidates in both models: the saved control's original selected epoch and epoch 100. Held-out testing compares sensor targets shared by both models and includes MAE, RMSE, P90, counts and the other task metrics. The primary comparison starts with GT/raw.

## Results

The four saved control protocols were verified. CUDA smoke checks with real samples covered updates and common entrance targets in all four training conditions. A small GT/raw run verified validation checkpoint selection and paired test reporting. Parameter count decreased from 5,704,228 to 3,710,884 (34.9%). Full training, held-out results, TFLite file size and runtime are pending.

## Interpretation

The scalar output targets the app's entrance-distance use case. Compare entrance error and coverage against the dense model, alongside angle and class-wise signal metrics. Dense depth-map metrics remain applicable to the main-only control.
