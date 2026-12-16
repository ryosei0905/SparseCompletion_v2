# 学習時だけ深度マップを使う入口距離回帰 / Dense supervision for entrance-distance regression

## 目的

[統合の入口距離直接回帰版](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-integrated-depth-entrance-regression-v1)の2〜5 m入口MAEは1.255 m、統合の軽量深度マップ版は0.918 mだった。訓練時の画素深度から共有エンコーダーに追加の教師を与え、同じ入口距離の推論構成で近距離の誤差を減らせるかを検証する。

## 方法

- 統合直接回帰版のEfficientNet-B0、4点・直接角度・信号・bbox・横断歩道の有無・入口距離ヘッドを使用。入口距離の学習はSmooth L1で2〜5 mを2倍に重み付けする。
- **学習時のみ**4段の軽量デコーダーを追加し、画素深度のSoftDeltaを補助損失にする。同じGTまたはPseudo教師と既存の2〜5 mの2倍重みを使用。補助損失係数は対照の既存ログで画素深度損失の尺度が回帰より大きいことを踏まえ、初回案として **0.05** に固定した。
- 外部ImVisibleは従来どおり信号だけに使う。修正済み深度マスク、同時学習、固定分割、100エポック、seed 42・43・44、FP32、自前バッチ32。
- 主対照は同じ条件の統合直接回帰。GT/rawはその保存済み重みを使い、`main-only`、単独回帰、統合の軽量深度マップも併記する。ほかの条件では利用可能な同条件の対照を表示する。共通のエポック候補と検証スコアで採用重みを選ぶ。
- 検証と推論では入口距離を出す。トレーニング再開用の重みとは別に、補助デコーダーを除いた `*_inference.pt` を保存する。`inference_weights.json` に推論用モデル設定と重みのハッシュを記録する。

## 実行方法 / Usage

```powershell
.\START_DEPTH_DENSE_SUPERVISION.cmd --verify --condition all
.\START_DEPTH_DENSE_SUPERVISION.cmd --condition gt/raw
.\START_DEPTH_DENSE_SUPERVISION.cmd --condition gt/raw pseudo/raw
.\START_DEPTH_DENSE_SUPERVISION.cmd --condition all
```

引数なしはGT/raw。各条件で新規3 seed、全条件で12試行。共有チェックアウトの `.local/depth_entrance_dense_supervision_v1/<条件>/` に比較結果と推論用重みを保存する。

## 結果

全4教師条件の照合、41件のテスト、GT/raw・Pseudo/canonicalの実データによるCUDA更新を確認した。補助デコーダーを除いた推論チェックポイントを別モデルに厳密に読み込み、出力が一致した。学習時は3,971,133パラメータ、推論時は統合直接回帰と同じ3,717,052パラメータ。本学習の精度・TFLite実測は未取得。

## 考察

入口距離のMAE・P90が改善するときに、角度やクラス別信号精度も保てるかを比較する。画素深度の補助損失で学習時の計算量は増える。推論用モデルは入口距離と既存の信号・横断歩道の出力を持つ。

## Purpose

Test whether auxiliary dense depth supervision during training improves 2–5 m entrance-distance regression with the same inference architecture.

## Method

Add the four-stage lightweight depth decoder only during training. Train its output with the same GT or pseudo targets and near-weighted SoftDelta, scaled by 0.05. Keep the integrated scalar model's other objectives and schedules. Compare with the saved integrated scalar control when available under the same supervision condition. The inference checkpoint excludes the auxiliary depth decoder.

## Results

Verified the four condition inputs, 41 tests and CUDA updates using real GT/raw and pseudo/canonical data. The standalone inference checkpoint loads strictly and reproduces the evaluation outputs. Parameter counts are 3,971,133 in training and 3,717,052 at inference. Full training and mobile benchmarks are pending.

## Interpretation

Evaluate the size-preserving change using entrance MAE, RMSE and P90 with the same validation selection, and check the other tasks for changes.
