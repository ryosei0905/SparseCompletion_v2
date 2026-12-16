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

GT/rawはseed 42・43・44が各100エポックを完了した。自前テスト1,074枚で同一の入口645箇所を評価し、2〜5 mは222箇所。外部信号テストはImVisible 1,044枚。共通の検証スコアで選んだエポックは、seed順に `main-only` が72・100・100、単独回帰が100・100・79、統合深度マップが100・69・79、統合直接回帰が72・100・79。選定エポックの候補を揃えて再選定したため、統合深度マップの値は以前の公表値と異なる。

| 指標 / Metric（3 seed平均） | main-only | 単独回帰 / Standalone scalar | 統合深度マップ / Integrated dense | 統合直接回帰 / Integrated scalar |
| --- | ---: | ---: | ---: | ---: |
| 全距離の入口MAE (m) | 2.276 | 1.680 | 1.458 | 1.736 |
| 2〜5 m入口MAE (m) | 1.284 | 1.386 | 0.918 | 1.255 |
| 2〜5 m入口RMSE (m) | 2.115 | 2.241 | 1.968 | 2.037 |
| 2〜5 m入口P90 (m) | 3.342 | 3.714 | 1.906 | 3.338 |
| 2中点角度MAE (°) | 13.243 | 9.318 | 8.934 | 8.342 |
| 中心線32 px以上の角度MAE (°) | 11.692 | 7.516 | 7.455 | 6.616 |
| 直接角度MAE (°) | — | — | 6.249 | 6.348 |
| 自前信号macro F1 | 0.8977 | 0.9190 | 0.9289 | 0.9274 |
| ImVisible信号macro F1 | 0.5373 | 0.6065 | 0.9201 | 0.9185 |
| パラメータ数 / Parameters | 5,704,228 | 3,710,884 | 3,947,836 | 3,717,052 |

| 信号クラス / Signal class | 自前・統合深度マップ P/R/F1 (%) | 自前・統合直接回帰 P/R/F1 (%) | ImVisible・統合深度マップ P/R/F1 (%) | ImVisible・統合直接回帰 P/R/F1 (%) |
| --- | ---: | ---: | ---: | ---: |
| No-Light | 98.44 / 99.58 / 99.01 | 98.47 / 99.33 / 98.90 | 89.87 / 90.79 / 90.32 | 90.23 / 90.08 / 90.14 |
| Red | 94.55 / 86.01 / 90.07 | 93.74 / 86.42 / 89.93 | 91.22 / 90.16 / 90.67 | 91.61 / 90.16 / 90.86 |
| Green | 93.90 / 85.71 / 89.60 | 91.65 / 87.30 / 89.39 | 95.24 / 94.82 / 95.03 | 94.02 / 95.09 / 94.55 |

| seed | 2〜5 m入口MAE (m) 単独回帰 / 統合深度マップ / 統合直接回帰 | 2〜5 m入口P90 (m) 単独回帰 / 統合深度マップ / 統合直接回帰 |
| --- | ---: | ---: |
| 42 | 1.318 / 0.981 / 1.242 | 3.387 / 1.973 / 3.265 |
| 43 | 1.472 / 0.937 / 1.237 | 4.247 / 2.278 / 3.369 |
| 44 | 1.369 / 0.837 / 1.287 | 3.509 / 1.465 / 3.380 |

ほかの3教師条件は本学習待ち。TFLiteの容量と推論速度は実測待ち。

## 考察

単独回帰に対しては2〜5 mの入口MAEとP90が全seedで改善し、平均でそれぞれ0.131 m、0.376 m下がった。bbox・直接角度・外部信号学習・距離の重みなどを同時に変更した結果として扱う。統合深度マップに対しては同じ距離帯のMAEとP90が全seedで悪化し、平均差は0.337 mと1.432 m。パラメータ削減は5.8%だった。

採用重みを再推論した入口MAEは、統合深度マップと統合直接回帰で、2〜3 m（40箇所）が1.641 mと2.465 m、3〜4 m（83箇所）が0.805 mと1.254 m、4〜5 m（99箇所）が0.721 mと0.767 m。正解2〜5 mの入口を5 m以上と推定した割合は17.6%と33.5%。単独回帰の37.4%からは改善している。

統合直接回帰は2中点角度MAEの平均が小さいものの、統合深度マップに対して改善したのはseed 43。直接角度MAEは小幅悪化した。自前Greenは再現率が85.71%から87.30%に上がり、適合率は93.90%から91.65%に下がった。2〜5 mの距離精度を優先する現時点の候補は統合深度マップとする。

## Purpose

Combine the saved integrated training recipe with scalar entrance-distance regression. The primary outcome is entrance distance error at 2–5 m, alongside crosswalk angle, signal classification and model size.

## Method

EfficientNet-B0 feeds the four-point and direct-angle heads, box and objectness heads, three-class signal head and a small entrance-distance regressor. The regressor replaces the dense decoder, with double loss weight for entrance targets in [2, 5) metres. Use the corrected sensor mask, joint self-data training and separate signal-only ImVisible V2 batches from epoch six. Use the fixed dataset, FP32, batch size 32 and 100 epochs for seeds 42, 43, and 44. Evaluate the saved main-only, standalone scalar and integrated dense controls when available under the same supervision condition. Evaluate all models on shared targets and select checkpoints from the same validation epoch pool for each seed. The comparison records held-out entrance errors, angle errors and signal metrics, including the reviewed ImVisible external test.

## Results

GT/raw completed 100 epochs for each of three seeds. The tables report matched validation-selected checkpoints evaluated on 1,074 in-house images, 645 entrances (222 at 2–5 m), and 1,044 ImVisible images. Other supervision conditions and TFLite measurements are pending.

## Interpretation

Compared with standalone regression, the integrated scalar model lowered 2–5 m MAE and P90 across all three seeds. Compared with the integrated depth map, the scalar model had 5.8% fewer parameters, while MAE and P90 increased in all three seeds. The average point-angle MAE improved against integrated dense, driven by seed 43. In-house Green recall improved and precision fell. The integrated dense model remains the candidate when accuracy at 2–5 m is prioritized.

The selected models were replayed by distance band. At 2–3 m, MAE was 1.641 m with integrated dense and 2.465 m with integrated scalar. The fraction of 2–5 m entrances predicted at 5 m or farther was 17.6% for integrated dense, 33.5% for integrated scalar and 37.4% for standalone scalar.
