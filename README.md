# 入口距離を直接回帰する統合モデル / Integrated direct entrance-distance regression

## 目的

[入口距離の直接回帰版](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-16-depth-entrance-distance-regression-v1)で確認したモデル規模・角度・信号の改善を、[統合V3/V4共通1位の軽量版](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1)の学習設定と組み合わせる。前回の直接回帰では2〜5 mの入口MAEが1.284 mから1.386 mに増えた。今回の主な評価はその距離帯のMAE・RMSE・P90。

## 方法

- **構造**　EfficientNet-B0を共有し、信号3クラス、横断歩道の有無とbbox、4点座標、直接角度、候補ごとの入口距離を出力する。高さ推定は省く。入口距離ヘッドはエンコーダー中間段で読んだ局所特徴・全体特徴・入口座標を使う。マップを生成する深度デコーダーは省く。
- **入口距離**　正解の手前2点の中点を中心に最大9×9画素を取り、有効深度が10画素以上ある場合の中央値を教師にする。修正済みの欠損マスクを使用する。GTはセンサ、Pseudoは訓練用の擬似深度。Smooth L1で回帰し、教師距離が2 m以上5 m未満の入口スロットを2倍に重み付けする。重みの合計で正規化する。
- **特徴を読む位置**　最初の5エポックは正解位置を使う。6〜20エポックで、予測位置が正解から8画素以内のときに徐々に予測位置へ移す。評価・推論は予測位置から距離を出す。canonicalでの予測位置はBL・BRの中点で近似し、正解距離は元の意味付き手前2点から作る。rawでの推定位置には意味付きの手前2点を使う。
- **統合の学習条件**　自前の信号・角度・有無・bbox・距離を1エポック目から同時学習する。ImVisible v2は6エポック目から、自前32枚とは別に1更新あたりRed 4・Green 4・No-Light 8枚を信号損失だけへ使い、外部画像の順伝播中はエンコーダーのバッチ正規化統計を固定する。画像拡張なし。100エポック、seed 42／43／44、FP32・TF32無効、既存のAdamW・OneCycleLR、固定 `final` 分割（訓練3,727、検証528、テスト1,074枚）。

### 比較するモデル / Controls

| 保存済み対照 / Saved control | 比較で分かること / Comparison |
| --- | --- |
| `main-only` | 研究共通の基準に対する統合結果 / Comparison with the common research baseline |
| 単独の入口距離直接回帰 / Standalone regression | 同じ出力形式のモデルに統合設定を加えた効果 / Combined effect of the integrated recipe with scalar outputs |
| 統合の軽量深度マップ版 / Integrated lightweight dense | 統合設定で画素深度を入口距離1値へ置き換えた場合の差 / Effect of replacing the dense depth output and objective inside the integrated recipe |

GT/rawは3対照が揃う。ほかの教師条件は同じ条件の保存済み対照で比較し、導入時点では `main-only` が利用可能。対照は保存済み重みを再評価する。互いに比較できる2中点角度MAE・2〜5 m入口距離RMSE・自前信号macro F1で検証スコアを計算する。対照の `main-only` の100エポック目の3 seed平均を相対スコアの基準とする。各seedの選定候補は、元のmain-only採用エポックと100エポック目のうち、全対照に共通して保存されているエポック。この候補を揃え、各モデルを検証で個別に選び直す。

テストは入口ごとの距離MAE・RMSE・P90と評価件数、自前の2中点角度と直接角度、信号クラス別precision・recall・F1、横断歩道の有無を評価する。同じImVisibleテスト1,044枚でクラス別指標も比較する。画素単位の深度指標は深度マップを出すモデルに対応する。

## 学習手順 / Usage

```powershell
.\START_INTEGRATED_ENTRANCE.cmd --verify --condition all
.\START_INTEGRATED_ENTRANCE.cmd --condition gt/raw
.\START_INTEGRATED_ENTRANCE.cmd --condition gt/raw pseudo/raw
.\START_INTEGRATED_ENTRANCE.cmd --condition all
```

引数なしはGT/raw。4教師条件を個別・複数指定できる。1条件3 seed、全4条件は12試行。各エポックの重みを保存し、中断後は同じコマンドで再開する。出力先は共有チェックアウトの `.local/integrated_depth_entrance_regression_v1/<条件>/`。`selection_lock.json` に選定エポック、`comparison.csv` と `comparison.json` に対照ごとのseed別・平均差を保存する。

## 結果

4教師条件のデータと保存済み対照を照合し、全条件で実データを使ったCUDA更新を確認した。GT/rawの小規模スモークで、ImVisibleの信号更新、検証での重み選定、3対照との自前・外部テスト比較表出力も確認した。モデルのパラメータは3,717,052。正式な100エポック学習・テスト評価とTFLite実測は実行待ち。

## 考察

前回の単独回帰版と比較して、特に2〜4 mの過大推定が減るかを確認する。統合の深度マップ版との比較では、入口の距離誤差を保ちつつ深度デコーダーを省く効果を見る。今回の統合対比ではbbox・直接角度・外部信号学習・距離への重みなどが変わるので、単独回帰版との差は統合設定全体の結果として扱う。

## Purpose

Combine the saved integrated training recipe with scalar entrance-distance regression. The primary outcome is entrance distance error at 2–5 m, alongside crosswalk angle, signal classification and model size.

## Method

EfficientNet-B0 feeds the four-point and direct-angle heads, box and objectness heads, three-class signal head and a small entrance-distance regressor. The regressor replaces the dense decoder, with double loss weight for entrance targets in [2, 5) metres. Use the corrected sensor mask, joint self-data training and separate signal-only ImVisible V2 batches from epoch six. Use the fixed dataset, FP32, batch size 32 and 100 epochs for seeds 42, 43, and 44. Evaluate the saved main-only, standalone scalar and integrated dense controls when available under the same supervision condition. Evaluate all models on shared targets and select checkpoints from the same validation epoch pool for each seed. The comparison records held-out entrance errors, angle errors and signal metrics, including the reviewed ImVisible external test.

## Results

All four condition manifests and available controls passed verification, and each condition completed a small CUDA training update with real samples. The GT/raw smoke test also exercised external signal updates, validation selection and the paired final/ImVisible reports against all three controls. The model contains 3,717,052 parameters. Full training, test performance and TFLite measurements are pending.

## Interpretation

Evaluate whether the integrated approach reduces overestimation at the nearest entrance distances while preserving angle and signal performance. Comparisons against standalone regression reflect the integrated recipe as a package. The integrated dense control helps assess the scalar distance formulation within the integrated recipe.
