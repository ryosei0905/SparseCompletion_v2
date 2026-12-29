# 統合候補 E：色処理の追加 / Integrated candidate E

## 目的 / Objective

統合候補Dに色処理を一つだけ加え、明所で色が薄く見える信号の誤 Green を減らせるか検証する。色処理の単独実験は未完了のため、優良手法を先に決めず、候補ごとに独立した実験IDで学習・比較する。

Add one color method at a time to candidate D. The six isolated color experiments are not yet evaluated, so this branch does not assume a winner. Each profile has a separate identity and result path.

## 方法 / Method

入力は従来の 256×512 RGB、3チャネルを保つ。固定処理は saturation・clahe・color-difference・gamma で、訓練・検証・テストおよび ImVisible の信号画像に同じ変換を適用する。確率的処理は exposure-saturation・white-balance で、訓練画像だけに seed・epoch・画像番号に基づいて適用する。深度の欠損マスク、正解値、分割は変更しない。Dの ImVisible 混合と難例学習は維持する。

Keep 256×512 three-channel RGB. Fixed profiles (saturation, clahe, color-difference, gamma) transform train, validation, test and external signal images consistently. Random profiles (exposure-saturation, white-balance) affect training images only, deterministically by seed, epoch and index. Depth masks, labels and splits remain unchanged. D's ImVisible mixture and hard-negative loss remain active.

FP32、batch 32、100 epoch、seed 42/43/44、GT/pseudo × raw/canonical、検証総合スコアでの重み選定を使用する。結果をDと比較し、testを使って色処理パラメータを調整しない。

Use FP32, batch 32, 100 epochs, seeds 42/43/44, selectable supervision conditions and validation-only checkpoint selection. Compare with D without tuning on test.

## 実行方法 / Run

```powershell
.\START_INTEGRATED_SIGNAL_E.cmd --verify --condition gt/raw --color-profile saturation
.\START_INTEGRATED_SIGNAL_E.cmd --condition gt/raw --color-profile saturation
.\START_INTEGRATED_SIGNAL_E.cmd --condition pseudo/raw --color-profile exposure-saturation
```

`--color-profile` は必須。6候補を一度に実行せず、個別実験として選ぶ。出力は `.local/integrated_color_processing_v1/<condition>/<config-id>/`。学習は手動開始。

`--color-profile` is required. Select each profile separately. Outputs use distinct configuration IDs. Training starts manually.

## 結果 / Results

構文検査と `--verify --condition gt/raw --color-profile saturation` が通過。本学習・テスト・実機評価は未実施。

Syntax and GT/raw saturation verification passed. Training, test and device results are pending.

## 考察 / Discussion

色補正が明所のRed/Greenの見え方を助けても、No-Lightの擬似的な発色や深度入力の分布変化を招く可能性がある。クラス別指標、誤 Green 件数、角度MAE、近距離RMSE、保留率をDと同条件で評価する。

Color changes may help faint signals but can also create false colors on No-Light or shift depth inputs. Compare class metrics, unsafe false Green, angle MAE and near-depth RMSE with D.

---

## 親ブランチDの記録 / Parent D record

# 統合候補 D：外部信号画像と難例学習 / Integrated candidate D

## 目的 / Objective

軽量深度デコーダーを用いる統合モデルに信号画像と難例学習を加え、No-Light・Red を Green とする誤りを減らしつつ、角度と深度を維持できるか調べる。

Test whether external signal-only images and in-house hard negatives reduce unsafe false Green in the integrated lightweight-decoder model without harming angle or depth.

## 方法 / Method

統合 V3 の共通順位1（EfficientNet-B0、bbox補助あり・高さなし、拡張なし、4点＋直接角度、2～5 m 深度重み2倍、同時学習）を基に、既存の4段軽量深度デコーダーを使う。自前32枚/更新に ImVisible の目視済み No-Light 8・Red 4・Green 4枚を加え、外部画像には重み0.5の信号損失だけを適用する。自前 Red・No-Light それぞれのうち Green と誤認しやすい上位25%に重み0.5の追加交差エントロピーをかける。

The base is Integrated V3 rank one with its lightweight depth decoder. Add 8/4/4 reviewed ImVisible No-Light/Red/Green images to each update for signal-only loss (weight 0.5). Add cross entropy (weight 0.5) to the top 25% most Green-prone in-house Red and No-Light samples within each class.

固定 final 分割、FP32、batch 32、100 epoch、seed 42/43/44、既存の検証総合スコアで重みを選ぶ条件は維持する。GT/pseudo × raw/canonical を指定できる。対照は既存の統合 V3 共通順位1と軽量デコーダー単独結果。

Keep the final split, FP32, batch 32, 100 epochs, seeds 42/43/44 and validation-score selection. Four supervision conditions are selectable. Controls are the saved Integrated V3 rank-one and lightweight-decoder-only runs.

## 実行方法 / Run

```powershell
.\START_INTEGRATED_SIGNAL_D.cmd --verify --condition gt/raw
.\START_INTEGRATED_SIGNAL_D.cmd --condition gt/raw
.\START_INTEGRATED_SIGNAL_D.cmd --condition gt/canonical pseudo/raw pseudo/canonical
```

引数なしは GT/raw。学習は手動開始。出力先は `.local/integrated_signal_mix_hard_negative_v1/<condition>/<config-id>/`。

No arguments select GT/raw. Training is manually started. Results are stored at the path above.

## 結果 / Results

`--verify --condition gt/raw` で入力と構成を確認済み。本学習、テスト、実機評価は未実施。

GT/raw input and configuration verification passed. Training, test and device evaluation are pending.

## 考察 / Discussion

信号に有利でも共有特徴の変化で角度・深度が悪化する可能性がある。同一テストでクラス別 precision・recall・F1、誤 Green 件数、2点角度 MAE、2～5 m 深度 RMSE、モデル容量を比較する。

The shared encoder may trade signal gains for angle or depth losses. Compare class metrics, unsafe false Green, angle MAE, near-depth RMSE and size on the same test set.

---

## 元ブランチの記録 / Parent-branch record

# 統合モデルのエンコーダー・デコーダー比較 / Integrated mobile model comparison

## 第一候補のファイル / Recommended export

**[seed 44・epoch 87のFP16ファイルを開く](https://github.com/ryosei0905/SparseCompletion_v2/blob/2026-12-15-integrated-tflite-models-v1/models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp16.tflite)** · [全seed・FP32も含む一覧](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1/models/recommended)

この学習ブランチの `--profile decoder` が、EfficientNet-B0＋4段軽量深度デコーダー（GT/raw、構成ID `cba54ab97556df5a8042`）。上のファイルは[配布ブランチ](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1)の `models/recommended/` にあり、3 seed中で検証総合スコアが最大のseed 44を使う。

The recommended download is the validation-selected GT/raw seed-44, epoch-87 FP16 export of this branch's `decoder` profile. The distribution branch carries all three seeds and both precisions.

| 確認したい内容 / Where to look | 対応するファイル / Entry point |
| --- | --- |
| 4構成の切り替えと学習 / Train the four configurations | [`START_INTEGRATED.cmd`](START_INTEGRATED.cmd) → [`integrated_mobile.py`](integrated_mobile.py) |
| 共有エンコーダー・各ヘッド・深度デコーダー / Model architecture | [`model.py`](model.py) |
| 統合学習の設定と実行 / Integrated training | [`integration_grid.py`](integration_grid.py) · [`integrated_multitask.py`](integrated_multitask.py) |
| TFLite変換と固定テスト / TFLite export and test | [`export_branch_tflite.py`](export_branch_tflite.py) · [`evaluate_branch_tflite.py`](evaluate_branch_tflite.py) |
| 数値の比較・再実行 / Measurements and reproduction | [TFLite評価](#学習済みモデルのtflite評価--trained-tflite-evaluation) · [実行方法](#実行方法--usage) |

ローカルの選定記録は `.local/integrated_search_depth_mask/runs/gt_raw/cba54ab97556df5a8042/selection_lock.json`。seed 44のPyTorch重みは同じフォルダの `seed_44/v3_gt_raw_efficientnet_b0_softdelta_last.pt` にある。

## 目的

統合V3/V4の共通1位を出発点に、共有エンコーダーと深度デコーダーの軽量化が3タスクの精度と推論負荷に与える影響を調べる。個別の比較で得た知見を、共通1位の学習条件で検証する。

## 方法

| `--profile` | エンコーダー | 深度デコーダー | 推論時パラメータ数 |
| --- | --- | --- | ---: |
| `baseline` | EfficientNet-B0 | 従来型 | 5,710,396 |
| `encoder` | MobileOne-S0 | 従来型 | 3,985,152 |
| `decoder` | EfficientNet-B0 | 軽量型 | 3,947,836 |
| `encoder-decoder` | MobileOne-S0 | 軽量型 | 1,817,088 |

[既存のエンコーダー比較](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-10-encoder-comparison-v1)では、GT/rawのB0以外の候補のうち、MobileOne-S0が2点角度MAEと信号macro F1で最良。近距離RMSEではMobileNetV2が最良だった。今回は3タスクをまとめて評価するため、代替エンコーダーをMobileOne-S0に絞った。[軽量デコーダー比較](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-lightweight-v1)の軽量型は、スキップ特徴の連結を加算に置き換え、通常の畳み込みを深さ方向とチャネル方向に分ける。TFLite変換時にはMobileOneの学習用分岐を融合する。

4構成すべてで共通1位の学習条件を使う。bbox補助あり、カメラ高さと画像拡張なし、ImVisible v2は信号損失のみに使用、4点座標と直接角度を学習、修正済みの深度欠損マスク、2〜5 mの深度損失を2倍、同時学習。finalの固定分割、自前画像32枚／更新、100エポック、seed 42・43・44、FP32（TF32無効）。移入元GT/rawのepoch 100を基準とする検証スコアで各seedの重みを選ぶ。旧 `main-only` は研究全体の参照として位置付け、この2×2では同じ統合設定にそろえた `baseline` を対照とする。

## 結果

GT/rawで新規9試行が各100エポックに到達した。共通1位（`225dc4fbfc54de6f1c47`）の保存済み3試行と合わせ、検証で選定した12個の重みのSHA-256を照合した。以下はPyTorchの自前テスト1,074枚とImVisibleテスト1,044枚での3 seed平均。

| 構成 / Profile | 2点角度MAE (°) ↓ | 直接角度MAE (°) ↓ | 全距離RMSE (m) ↓ | 2–5 m RMSE (m) ↓ | 自前信号macro F1 ↑ | ImVisible macro F1 ↑ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | **8.110** | 6.473 | 1.7205 | 0.7331 | **0.9352** | **0.9247** |
| encoder | 9.084 | 7.046 | 1.7792 | 0.7240 | 0.9092 | 0.8765 |
| decoder | 8.295 | **6.334** | **1.6987** | **0.6900** | 0.9342 | 0.9200 |
| encoder-decoder | 9.181 | 7.281 | 1.7781 | 0.7530 | 0.9195 | 0.8936 |

| 構成 / Profile | 全距離 δ₁ | 0.5–5 m δ₁ | 2–5 m δ₁ | 5–10 m δ₁ | 10–20 m δ₁ | 推定入口位置の2–5 m MAE / Predicted entrance MAE (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline | 86.39% | 90.43% | 91.73% | 85.25% | 77.21% | 0.925 |
| encoder | 84.37% | 89.64% | 90.95% | 82.10% | 74.03% | 0.998 |
| decoder | 86.32% | 90.66% | 92.00% | 85.01% | 76.83% | 0.932 |
| encoder-decoder | 84.20% | 88.88% | 90.09% | 82.30% | 75.03% | 1.287 |

| 構成 / Profile | 自前Green precision | 自前Green recall | 自前Green F1 |
| --- | ---: | ---: | ---: |
| baseline | 92.50% | 86.51% | 89.26% |
| encoder | 93.72% | 80.16% | 86.34% |
| decoder | 94.16% | 87.30% | 90.53% |
| encoder-decoder | 95.45% | 83.33% | 88.98% |

学習済みのB0＋従来・軽量デコーダーをFP32・FP16で変換・評価した。MobileOneの2構成は今後の変換対象。初期化した `encoder-decoder` の変換確認はFP32 6.92 MiB、FP16 3.48 MiB。 [保存済みのTFLite評価一覧](https://github.com/ryosei0905/SparseCompletion_v2/blob/main/TFLITE_RESULTS.md)

## 考察と採用判断

EfficientNet-B0と軽量デコーダーの組み合わせが、精度と軽さを両立する候補。推論時パラメータは30.9%減り、2〜5 m RMSEは3 seedすべてで改善して平均4.31 cm低下した。直接角度MAEは0.139°改善した。2点角度MAEは平均0.185°増加し、seed 43で9.816°だった。推定入口位置での距離MAEは0.925 mから0.932 mで、画像全体の近距離RMSEほどの改善は得られなかった。

自前の信号macro F1は0.0010、ImVisibleは0.0048低下した一方、自前Greenの適合率・再現率・F1は上がった。MobileOne-S0への変更を含む2構成は、共通1位より2点角度MAEが大きく、自前とImVisibleの信号macro F1も低かった。軽量デコーダーの採否に向け、学習済みTFLiteで精度・容量・PC推論時間を比較した。

## 学習済みモデルのTFLite評価 / Trained TFLite evaluation

GT/rawで学習済みの統合V3/V4共通1位と、EfficientNet-B0＋軽量デコーダーを比較した。seed 42・43・44の検証選定重みをFP32とFP16の両方に変換し、自前テスト1,074枚とImVisibleテスト1,044枚で評価した。F1はmacro平均。

The shared Integrated V3/V4 winner and EfficientNet-B0 with the lightweight decoder were compared using the GT/raw checkpoints selected on validation for seeds 42, 43 and 44. Both TFLite formats were tested on 1,074 in-house images and 1,044 ImVisible images. F1 is macro-averaged.

CPUはWindowsのAMD Ryzen 7 9700X、TFLite XNNPACK・4スレッド。横256×縦512の画像を1枚ずつ入力し、各ファイルの自前テストの先頭10枚を除いたTFLite呼び出し時間を計測した。表の中央値とP90は各seedの値を平均した。FP16は重みを半精度で格納し、入力と出力はFP32。

CPU inference was measured on Windows with an AMD Ryzen 7 9700X and TFLite XNNPACK using four threads. One 256 × 512 image was passed per call. The first 10 in-house images per model were excluded. The reported median and P90 are means of the seed-level statistics. FP16 stores weights in half precision and keeps FP32 input and output.

| 構成 / Configuration | 形式 / Format | 容量 (MiB) | CPU中央値 / Median (ms) | CPU P90 (ms) | 2点角度 MAE (°) | 直接角度 MAE (°) | 2–5 m RMSE (m) | 自前 F1 | ImVisible F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0＋従来デコーダー | FP32 | 21.79 | 25.92 | 26.47 | 8.110 | 6.473 | 0.7331 | 0.9352 | 0.9247 |
| B0＋従来デコーダー | FP16 | 10.96 | 25.91 | 26.47 | 8.108 | 6.473 | 0.7334 | 0.9352 | 0.9244 |
| B0＋軽量デコーダー | FP32 | 15.05 | 9.15 | 9.57 | 8.295 | 6.334 | 0.6900 | 0.9342 | 0.9200 |
| B0＋軽量デコーダー | FP16 | 7.58 | 9.13 | 9.57 | 8.304 | 6.331 | 0.6901 | 0.9342 | 0.9200 |

FP16同士では、軽量型で容量が30.9%、CPU推論中央値が64.8%減り、2〜5 m RMSEが4.33 cm改善した。2点角度MAEは0.196°増え、直接角度MAEは0.142°減った。近距離深度は3 seedすべてで改善した。2点角度はseed 42・44で改善し、43で大きく悪化した。入口の推定位置で読んだ深度MAEは0.9265 mから0.9332 mに増えた。自前GreenのF1は89.26%から90.53%に改善し、RedのF1は92.24%から90.70%に低下した。

Between the FP16 models, the lightweight decoder reduced file size by 30.9%, median CPU time by 64.8% and 2–5 m RMSE by 4.33 cm. Two-point angle MAE increased by 0.196°, while direct angle MAE decreased by 0.142°. Near-depth RMSE improved for every seed. The two-point angle improved for seeds 42 and 44 and worsened substantially for seed 43. Depth MAE sampled at the predicted entrance went from 0.9265 m to 0.9332 m. In-house Green F1 rose from 89.26% to 90.53%, while Red F1 fell from 92.24% to 90.70%.

軽量型のFP16はFP32からさらに49.6%小さくなり、このCPUでの速度差は0.02 msだった。変換確認の3画像では、軽量型FP16とPyTorchの画素単位の深度差が最大0.387 m、画像別P99の最大は0.100 mだった。端末での速度と距離案内の誤差は実機での測定が必要。

Lightweight FP16 was 49.6% smaller than lightweight FP32, with a 0.02 ms difference on this CPU. Across the three export-check images, the largest per-pixel depth difference between lightweight FP16 and PyTorch was 0.387 m, and the largest image-level P99 was 0.100 m. Phone latency and distance guidance accuracy require on-device measurement.

### 距離指標 / Depth metrics

入口は予測した手前側の位置で深度マップを読み、正解の入口深度と比較した。 / Entrance error compares depth sampled at the predicted near-side position with the ground-truth entrance depth.

| 構成 / Configuration | 形式 / Format | 全距離 RMSE (m) | 2–5 mの入口深度 MAE (m) |
| --- | --- | ---: | ---: |
| B0＋従来デコーダー | FP32 | 1.7205 | 0.9246 |
| B0＋従来デコーダー | FP16 | 1.7205 | 0.9265 |
| B0＋軽量デコーダー | FP32 | 1.6987 | 0.9316 |
| B0＋軽量デコーダー | FP16 | 1.6986 | 0.9332 |

### 信号のクラス別指標 / Per-class signal metrics

適合率・再現率・F1の順。各seedで算出して平均。 / Precision, recall and F1, averaged across seeds in that order.

| 構成 / Configuration | 形式 / Format | テスト / Test | No-Light (%) | Red (%) | Green (%) |
| --- | --- | ---: | ---: | ---: | ---: |
| B0＋従来デコーダー | FP32 | 自前 / In-house | 98.54 / 99.58 / 99.06 | 96.85 / 88.07 / 92.24 | 92.50 / 86.51 / 89.26 |
| B0＋従来デコーダー | FP32 | ImVisible | 90.22 / 92.14 / 91.16 | 92.91 / 89.48 / 91.16 | 95.12 / 95.09 / 95.09 |
| B0＋従来デコーダー | FP16 | 自前 / In-house | 98.54 / 99.58 / 99.06 | 96.85 / 88.07 / 92.24 | 92.50 / 86.51 / 89.26 |
| B0＋従来デコーダー | FP16 | ImVisible | 90.21 / 92.06 / 91.12 | 92.91 / 89.48 / 91.16 | 95.05 / 95.09 / 95.05 |
| B0＋軽量デコーダー | FP32 | 自前 / In-house | 98.64 / 99.44 / 99.04 | 93.63 / 88.07 / 90.70 | 94.16 / 87.30 / 90.53 |
| B0＋軽量デコーダー | FP32 | ImVisible | 89.67 / 90.95 / 90.30 | 92.15 / 89.62 / 90.86 | 94.75 / 94.91 / 94.83 |
| B0＋軽量デコーダー | FP16 | 自前 / In-house | 98.64 / 99.44 / 99.04 | 93.63 / 88.07 / 90.70 | 94.16 / 87.30 / 90.53 |
| B0＋軽量デコーダー | FP16 | ImVisible | 89.67 / 90.95 / 90.30 | 92.15 / 89.62 / 90.86 | 94.75 / 94.91 / 94.83 |

<details>
<summary>seed別の結果 / Per-seed results</summary>

| 構成 / Configuration | 形式 / Format | Seed | 採用 epoch | 2点角度 MAE (°) | 直接角度 MAE (°) | 2–5 m RMSE (m) | 自前 F1 | ImVisible F1 | CPU中央値 (ms) | CPU P90 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B0＋従来デコーダー | FP32 | 42 | 76 | 7.934 | 6.475 | 0.7171 | 0.9517 | 0.9196 | 25.89 | 26.44 |
| B0＋従来デコーダー | FP32 | 43 | 76 | 8.173 | 6.284 | 0.7402 | 0.9249 | 0.9240 | 25.95 | 26.48 |
| B0＋従来デコーダー | FP32 | 44 | 82 | 8.223 | 6.660 | 0.7422 | 0.9290 | 0.9306 | 25.94 | 26.48 |
| B0＋従来デコーダー | FP16 | 42 | 76 | 7.941 | 6.475 | 0.7176 | 0.9517 | 0.9188 | 25.88 | 26.45 |
| B0＋従来デコーダー | FP16 | 43 | 76 | 8.160 | 6.279 | 0.7403 | 0.9249 | 0.9240 | 25.91 | 26.46 |
| B0＋従来デコーダー | FP16 | 44 | 82 | 8.222 | 6.666 | 0.7423 | 0.9290 | 0.9306 | 25.94 | 26.50 |
| B0＋軽量デコーダー | FP32 | 42 | 76 | 7.480 | 6.595 | 0.7115 | 0.9285 | 0.9309 | 9.14 | 9.57 |
| B0＋軽量デコーダー | FP32 | 43 | 57 | 9.816 | 6.637 | 0.6466 | 0.9274 | 0.9092 | 9.17 | 9.59 |
| B0＋軽量デコーダー | FP32 | 44 | 87 | 7.590 | 5.769 | 0.7120 | 0.9468 | 0.9198 | 9.13 | 9.56 |
| B0＋軽量デコーダー | FP16 | 42 | 76 | 7.480 | 6.592 | 0.7112 | 0.9285 | 0.9309 | 9.10 | 9.53 |
| B0＋軽量デコーダー | FP16 | 43 | 57 | 9.844 | 6.637 | 0.6467 | 0.9274 | 0.9092 | 9.14 | 9.58 |
| B0＋軽量デコーダー | FP16 | 44 | 87 | 7.588 | 5.765 | 0.7123 | 0.9468 | 0.9198 | 9.15 | 9.61 |

</details>

[変換済み軽量モデル / Lightweight TFLite downloads](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1/models/recommended)

## 左右反転を使ったテスト / Horizontal-flip inference

GT/rawの共通1位とB0＋軽量デコーダーについて、各3 seedの選定重みを用い、自前1,074枚とImVisible 1,044枚でPyTorch評価した。反転入力の深度・bbox・4点を元座標に戻し、4点は各ペアの左右順を復元する。倍角ベクトルはsin成分の符号を戻す。平均条件では、元座標の深度・位置、正規化した倍角ベクトル、信号のクラス確率を平均する。元画像の集計が保存済みの評価と一致することを照合した。

Evaluate three selected GT/raw checkpoints each for the shared winner and B0 with the lightweight decoder, using PyTorch on 1,074 in-house and 1,044 ImVisible images. Map mirrored depth, boxes and keypoints back to the original coordinates, restore the left/right keypoint order, and reverse the sine component of the doubled-angle vector. The two-pass mode averages aligned depth and geometry, normalized angle vectors and signal probabilities. Original-image metrics reproduce the archived test.

| 構成 / Model | 入力 / Inference | 2点角度MAE (°) ↓ | 直接角度MAE (°) ↓ | 2–5 m RMSE (m) ↓ | 推定入口距離MAE (m) ↓ | 自前信号macro F1 ↑ | ImVisible macro F1 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 共通1位 / Shared winner | 元画像 / Original | 8.110 | 6.473 | 0.733 | 0.925 | 0.9352 | 0.9247 |
| 共通1位 / Shared winner | 反転のみ / Flip | 9.613 | 7.545 | 1.751 | 3.132 | 0.9249 | 0.9288 |
| 共通1位 / Shared winner | 元と反転の平均 / Two-pass average | 9.437 | 6.325 | 1.149 | 2.003 | 0.9273 | 0.9337 |
| B0＋軽量デコーダー / Lightweight decoder | 元画像 / Original | 8.295 | 6.334 | 0.690 | 0.932 | 0.9342 | 0.9200 |
| B0＋軽量デコーダー / Lightweight decoder | 反転のみ / Flip | 10.719 | 7.670 | 1.713 | 3.001 | 0.9192 | 0.9261 |
| B0＋軽量デコーダー / Lightweight decoder | 元と反転の平均 / Two-pass average | 10.053 | 6.299 | 1.107 | 1.907 | 0.9219 | 0.9303 |

3 seed対×2構成すべてで、反転のみの2〜5 m RMSEが0.98〜1.07 m、平均条件でも0.40〜0.44 m悪化した。平均では直接角度とImVisible信号macro F1はわずかに改善したものの、2点角度・近距離深度・自前信号は悪化した。3タスクを同時に使う用途では元画像1回の推論が適している。

Near-depth RMSE rose by 0.98–1.07 m with flipped input and by 0.40–0.44 m with two-pass averaging across all six checkpoints. Averaging slightly improved direct-angle MAE and ImVisible macro F1, while point-derived angle, near depth and in-house signal performance worsened. Original-input inference is preferable for the three tasks together.

反転処理を照合するため、RGB・正解深度・有効画素マスク・bbox・4点をすべて反転し、反転座標のまま全1,074枚を再評価した。2構成×3 seedで、元座標に予測を戻した上表の結果と比べ、2〜5 m RMSEの最大差は0.000000004 m、2点角度MAEは0.0000022°だった。信号混同行列は一致し、bbox IoUも座標系間の最大差が0.000001未満だった。

入口距離MAEは、連続座標を深度マップの整数画素に丸めて局所パッチを取るため、反転座標で丸め直すと対象数が227から225に変わり、最大0.104 mの差が出た。上表は全条件を元画像の座標系にそろえており、同じ227対象のセンサ深度と比較している。

As a cross-check, we reflected RGB, ground-truth depth, validity masks, boxes and keypoints together and reran all 1,074 images per checkpoint. Across both models and all three seeds, near-depth RMSE differed by at most 0.000000004 m and point-angle MAE by at most 0.0000022°. Signal confusion matrices matched exactly. Mirroring bbox coordinates in either direction gave IoUs within 0.000001. Rounding the entrance to a raster location in the reflected frame changed patch membership and the number of eligible entrances from 227 to 225. The table uses original-frame patches and the same 227 targets for each mode.

反転による近距離RMSEの増加に伴い、GTが2〜5 mの画素を遠く見積もる傾向が強まった。次の集計は、該当する深度を持つ1,070枚で指標を画像ごとに求め、その平均を3 seedで集計したもの。平均符号付き誤差は「予測深度 − センサ深度」。

Mirroring increased overestimation in the 2–5 m band. Compute each metric per image on the 1,070 images containing this band and average across images and three seeds. Signed error is predicted depth minus sensor depth.

| 構成 / Model | 平均符号付き誤差 / Mean signed error (m), original → flip | 5 m以上と推定した割合 / Predicted ≥5 m, original → flip |
| --- | ---: | ---: |
| 共通1位 / Shared winner | +0.086 → +0.583 | 7.51% → 15.07% |
| B0＋軽量デコーダー / Lightweight decoder | +0.064 → +0.576 | 6.82% → 14.61% |

固定分割の学習210セッションとテスト66セッションに重複はない。テストの撮影日5日はすべて学習にも含まれる。データ一覧は交差点ID・機種・天候を記録していないため、反転テストからは画像の向きへの感度を判断できる。新しい場所や撮影条件での精度は、それらの条件を訓練から外した実画像で測る必要がある。

The fixed split uses 210 training and 66 test sessions with no overlap. All five test capture dates occur in training. The manifest has no intersection, device or weather identifier. The flip test measures sensitivity to image orientation. Accuracy under new sites and capture conditions requires real images held out along those dimensions.

## 実行方法 / Usage

このブランチのチェックアウトで実行する。引数なしはGT/rawの4構成。保存済みの共通1位を照合して再利用するため、新規の上限は3構成×3 seed×100エポック。選択した条件で中断後に同じコマンドを実行すると続きから再開する。

Run from this checkout. With no arguments the launcher compares all four profiles on GT/raw, reusing the verified shared winner (at most 900 new epochs). Pass multiple conditions or profiles to select them in one command. Repeat the same command to resume.

```powershell
.\START_INTEGRATED.cmd --verify
.\START_INTEGRATED.cmd
.\START_INTEGRATED.cmd --condition gt/raw pseudo/raw --profile baseline decoder
.\START_INTEGRATED.cmd --verify --condition all
.\START_INTEGRATED.cmd --tflite --condition gt/raw
```

`--plan` は候補IDを書き出し、`--verify` は学習せず照合する。`--tflite` は学習後、FP32・FP16に変換して自前・ImVisibleテストとPC CPU計測を行う。`--export-only` を併用すると変換まで。PC計測は並列評価を避け、4スレッド・1画像ずつ入力し、最初の10画像を除いたTFLite呼び出し時間を集計する。

Use `--plan` for configuration IDs or `--verify` for a dry run. After training, `--tflite` exports FP32 and FP16 and evaluates both test sets. Use `--export-only` to stop after conversion. The PC CPU benchmark uses one evaluator, four TFLite threads, single-image inference, and ten warmup images.

- 比較表 / Comparison — `.local/integrated_search_depth_mask/mobile/encoder_decoder/<condition>/comparison.csv`
- TFLite評価 / TFLite evaluation — `tflite_test/test_mean_by_condition.csv` in the same condition directory.

## Purpose

Start from the shared winner of Integrated V3/V4 and measure the effects of changing the encoder, the depth decoder or both on the three tasks and deployment cost.

## Method

Train the four architectures in the table above with the shared winner’s protocol: bbox supervision, no height or augmentation, signal-only ImVisible v2 mixing, four points and a direct angle head, corrected missing-depth mask, twice the loss weight for 2–5 m depth, and joint training. Use the fixed final split, batch size 32, 100 epochs, FP32 with TF32 disabled, seeds 42/43/44 and the same validation selection. The original main-only experiment remains a project-wide reference. The shared winner provides the matched architecture control for this comparison.

## Results

The nine new GT/raw trials completed 100 epochs each. The tables above report three-seed PyTorch test means on 1,074 in-house images and 1,044 ImVisible images. Checksums of all 12 selected checkpoints matched the validation records. Trained B0 models with standard and lightweight decoders were exported and evaluated in both TFLite formats. Trained MobileOne exports and phone measurements are pending. The initialized model with both replacements exported successfully (6.92 MiB FP32 and 3.48 MiB FP16).

## Interpretation

EfficientNet-B0 with the lightweight decoder is the leading size–accuracy candidate. It uses 30.9% fewer inference parameters and improves 2–5 m RMSE in all three paired seeds (4.31 cm on average). Direct angle MAE improves by 0.139°, while two-point angle MAE increases by 0.185° on average. Predicted entrance MAE stays near 0.93 m. In-house and ImVisible macro F1 decline by 0.0010 and 0.0048 respectively, while in-house Green precision and recall rise. Both MobileOne variants have higher two-point angle MAE and lower signal macro F1 than the shared winner. The trained TFLite results above characterize accuracy, file size and PC latency. Deployment also requires latency measurements on the target phone.
