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

GT/rawの3 seed（42・43・44）が各100エポック完了した。自前テストは1,074枚、2〜5 mの距離評価は共通の222入口、ImVisibleテストは1,044枚。選定は各構成で同じ検証指標を使った。以下は3 seed平均。

| 指標 / Metric | 統合直接回帰 / Scalar control | 深度マップの教師あり / Scalar + dense supervision |
| --- | ---: | ---: |
| 全距離の入口MAE / All-range entrance MAE (m) | 1.736178 | 1.691644 |
| 2〜5 m入口MAE / Entrance MAE (m) | 1.255272 | 1.246769 |
| 2〜5 m入口RMSE / Entrance RMSE (m) | 2.037409 | 2.065515 |
| 2〜5 m入口P90 / Entrance P90 (m) | 3.337706 | 3.204802 |
| 2中点由来の角度MAE / Midpoint-derived angle MAE (°) | 8.341603 | 8.394472 |
| 直接角度MAE / Direct angle MAE (°) | 6.348027 | 6.361920 |
| 自前信号macro F1 / In-house signal macro F1 | 0.927377 | 0.931314 |
| ImVisible信号macro F1 / ImVisible signal macro F1 | 0.918519 | 0.917925 |
| 推論パラメータ数 / Inference parameters | 3,717,052 | 3,717,052 |

| 2〜5 mでの変化（教師あり − 対照）/ Paired change (m) | MAE | RMSE | P90 |
| --- | ---: | ---: | ---: |
| seed 42 | +0.011 | +0.091 | −0.200 |
| seed 43 | +0.091 | +0.223 | +0.008 |
| seed 44 | −0.128 | −0.229 | −0.207 |

選定エポックはseed 42・43・44の順に対照が72・100・79、教師ありが72・69・100。補助デコーダーを除いた `*_inference.pt` 3本のハッシュを照合し、保存済みの主要な自前指標を再現した。TFLite速度は未計測。

## 考察

近距離の入口MAEは平均で0.85 cm改善したが、改善はseed 44のみ。誤差の90パーセンタイルは平均で13.3 cm下がり、2 seedで改善した。大きな誤差に敏感なRMSEは平均で2.8 cm上がった。自前信号macro F1の平均は0.0039上がったが、改善したのはseed 43のみ。角度とImVisibleの平均はほぼ横ばいだった。

同じ222箇所を評価した統合の4段軽量深度マップ版は、2〜5 mの入口MAEが0.918 m、P90が1.906 m。深度マップの教師を追加した直接回帰版は、これら2指標で全seedにおいて深度マップ版を下回った。推論パラメータは深度マップ版より5.8%少ないが、近距離の入口精度を優先する場合は4段版が有力。

## Purpose

Test whether auxiliary dense depth supervision during training improves 2–5 m entrance-distance regression with the same inference architecture.

## Method

Add the four-stage lightweight depth decoder only during training. Train its output with the same GT or pseudo targets and near-weighted SoftDelta, scaled by 0.05. Keep the integrated scalar model's other objectives and schedules. Compare with the saved integrated scalar control when available under the same supervision condition. The inference checkpoint excludes the auxiliary depth decoder.

## Results

GT/raw completed 100 epochs for three seeds. The bilingual tables above give the held-out means and paired changes on 222 entrances at 2–5 m, using 1,074 in-house and 1,044 ImVisible test images for the relevant tasks. The saved scalar-only inference checkpoint hashes matched, and replay reproduced the in-house metrics. TFLite runtime remains unmeasured.

## Interpretation

Auxiliary supervision reduced mean near-range MAE by 0.85 cm, with improvement in one of three seeds. P90 improved by 13.3 cm on average, while RMSE increased by 2.8 cm. The integrated four-stage depth-map control achieved 0.918 m MAE and 1.906 m P90 on the same 222 entrances and outperformed the scalar variant on both metrics in each seed. The scalar inference model preserves a 5.8% parameter saving versus that control. The four-stage model remains the candidate when near-range entrance accuracy has priority.
