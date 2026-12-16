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

**GT/rawのseed 42・43・44が各100エポックを完了。** 自前テストは1,074枚。入口距離は同じ645箇所、うち2〜5 mは222箇所を両モデル・全seedで評価した。検証で選ばれたエポックは、seed順に対照72・100・100、回帰版100・100・79。採用重みと対応するエポックのSHA-256を確認した。

| 指標 / Metric（3 seed平均 / Mean） | main-only | 直接回帰 / Direct |
| --- | ---: | ---: |
| 入口距離 MAE・全距離 (m) | 2.276 | 1.680 |
| 入口距離 RMSE・全距離 (m) | 3.845 | 2.617 |
| 入口距離 P90・全距離 (m) | 6.022 | 4.325 |
| 入口距離 MAE・2〜5 m (m) | 1.284 | 1.386 |
| 入口距離 RMSE・2〜5 m (m) | 2.115 | 2.241 |
| 入口距離 P90・2〜5 m (m) | 3.342 | 3.714 |
| 2中点角度 MAE (°) | 13.243 | 9.318 |
| 正解中心線32 px以上の角度 MAE (°) | 11.692 | 7.516 |
| 4点座標誤差 (px) | 46.48 | 31.95 |
| 横断歩道の有無 F1 | 0.9062 | 0.9271 |
| 信号 accuracy | 0.9730 | 0.9773 |
| 信号 macro F1 | 0.8977 | 0.9190 |
| パラメータ数 / Parameters | 5,704,228 | 3,710,884 |

| 信号クラス / Signal class（枚数 / Support） | main-only Precision / Recall / F1 | 直接回帰 / Direct Precision / Recall / F1 |
| --- | ---: | ---: |
| No-Light（951） | 97.83 / 99.47 / 98.64% | 98.07 / 99.58 / 98.82% |
| Red（81） | 92.72 / 82.72 / 87.42% | 94.48 / 84.77 / 89.32% |
| Green（42） | 92.48 / 76.19 / 83.26% | 95.46 / 80.95 / 87.56% |

| seed | 2〜5 m入口MAE (m) main-only → Direct | 2〜5 m入口P90 (m) main-only → Direct | 2中点角度MAE (°) main-only → Direct | 信号macro F1 main-only → Direct |
| --- | ---: | ---: | ---: | ---: |
| 42 | 1.335 → 1.318 | 3.527 → 3.387 | 12.607 → 9.010 | 0.9039 → 0.9163 |
| 43 | 1.339 → 1.472 | 3.530 → 4.247 | 13.412 → 9.639 | 0.8839 → 0.9136 |
| 44 | 1.177 → 1.369 | 2.969 → 3.509 | 13.712 → 9.305 | 0.9055 → 0.9271 |

採用重みで再推論し、距離帯別に入口MAEを集計した。

| 正解距離帯 / Target distance (m) | 入口数 / Count | main-only MAE (m) | 直接回帰 / Direct MAE (m) |
| --- | ---: | ---: | ---: |
| 0.5以上2未満 | 7 | 2.725 | 4.781 |
| 2以上3未満 | 40 | 2.321 | 2.790 |
| 3以上4未満 | 83 | 1.099 | 1.318 |
| 4以上5未満 | 99 | 1.020 | 0.875 |
| 5以上10未満 | 268 | 1.725 | 1.126 |
| 10以上20未満 | 148 | 4.741 | 2.978 |

他の3教師条件は本学習待ち。TFLite変換後の容量・推論時間と、実機での対象選択は未評価。

## 考察

入口の全距離MAE・2中点角度MAE・信号macro F1は3 seedすべてで改善し、パラメータは34.9%減った。全距離の距離改善は主に5〜20 mから来ている。主評価帯の2〜5 mではMAEが10.2 cm、P90が37.2 cm増え、3 seed中2つで悪化した。

2〜5 mの符号付き平均誤差（予測−正解）は+0.518 mから+1.102 mに増えた。2〜5 mの入口を5 m以上と答えた割合は24.8%から37.4%。特徴を読む位置を正解入口に固定する診断でも、2〜5 mのMAEは対照0.707 m、直接回帰1.233 mだった。入口位置のずれに加え、回帰自体に近い距離を遠めに出す傾向がある。

回帰の訓練対象2,253箇所の内訳は、距離が0.5〜2 mで13、2〜3 mで89、3〜4 mで296、4〜5 mで335、5〜10 mで855、10〜20 mで665。5 m以上が67.5%、2〜3 mは4.0%で、等重みの損失では近距離の入口が少ない。この頻度差は過大推定の仮説の一つ。

検証で選ばれた重みの2〜5 m入口RMSEは平均1.892 mから1.811 mに改善し、テストでは2.115 mから2.241 mに悪化した。2〜5 mの距離案内への採用は保留し、距離損失の近距離重み付けを試すなら同じ回帰版を対照にして評価する。画像全体の深度RMSEは深度マップを出す対照の指標。

## Purpose

Compare direct entrance-distance regression against dense [main-only](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1). The output is one sensor-defined distance in metres per crossing slot.

## Method

Keep EfficientNet-B0, crosswalk presence, four keypoints and three signal classes. The candidate replaces the U-Net-like dense decoder with a small head using local encoder features, global features and the entrance position. It learns the median metric depth near the named near-edge midpoint. In training, eligible predicted centers within eight pixels are introduced gradually after the five depth-only epochs. Inference uses predicted keypoints only. Canonical inference approximates the entrance with the bottom pair and reports how often that pair corresponds to the named near edge.

Use the same data split, optimiser, 100 epochs, FP32, batch size 32 and seeds 42, 43 and 44. For both models, select checkpoints on validation using two-point angle MAE, 2–5 m entrance RMSE, and signal macro F1. Each seed has the same available epoch candidates in both models: the saved control's original selected epoch and epoch 100. Held-out testing compares sensor targets shared by both models and includes MAE, RMSE, P90, counts and the other task metrics. The primary comparison starts with GT/raw.

## Results

GT/raw completed 100 epochs for seeds 42, 43 and 44. The 1,074-image held-out split provided 645 shared entrance targets, including 222 at 2–5 m. The tables give the matched three-seed and per-seed results, including per-class signal scores. Parameters decreased from 5,704,228 to 3,710,884 (34.9%). Other training conditions and on-device evaluation are pending.

## Interpretation

Across all three seeds, direct regression improved all-range entrance MAE, two-midpoint angle MAE and signal macro F1. Most of the distance improvements occurred at 5–20 m. At 2–5 m, MAE rose by 0.102 m and P90 by 0.372 m, with regressions in two seeds. The mean signed error grew from +0.518 to +1.102 m. With the ground-truth position supplied for the distance readout, near-range MAE was 0.707 m for main-only and 1.233 m for direct regression, indicating that localization alone cannot account for the near-range error.

Of the 2,253 supervised training entrances, 67.5% were at least 5 m away and 4.0% were at 2–3 m. The uniform-loss training distribution offers one hypothesis for the near-range overestimation.

For the selected checkpoints, validation entrance RMSE at 2–5 m decreased from 1.892 to 1.811 m, whereas held-out entrance RMSE increased. The lightweight scalar model is a candidate for further comparison, with 2–5 m accuracy a priority in selection.
