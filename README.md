# 統合モデルのエンコーダー・デコーダー比較 / Integrated mobile model comparison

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

既存の共通1位のTFLiteはFP32 21.79 MiB、FP16 10.96 MiB。新規構成の学習済みTFLite変換・評価と端末実測は未実施。初期化した `encoder-decoder` の変換確認はFP32 6.92 MiB、FP16 3.48 MiB。 [保存済みのTFLite評価一覧](https://github.com/ryosei0905/SparseCompletion_v2/blob/main/TFLITE_RESULTS.md)

## 考察と採用判断

EfficientNet-B0と軽量デコーダーの組み合わせが、精度と軽さを両立する候補。推論時パラメータは30.9%減り、2〜5 m RMSEは3 seedすべてで改善して平均4.31 cm低下した。直接角度MAEは0.139°改善した。2点角度MAEは平均0.185°増加し、seed 43で9.816°だった。推定入口位置での距離MAEは0.925 mから0.932 mで、画像全体の近距離RMSEほどの改善は得られなかった。

自前の信号macro F1は0.0010、ImVisibleは0.0048低下した一方、自前Greenの適合率・再現率・F1は上がった。MobileOne-S0への変更を含む2構成は、共通1位より2点角度MAEが大きく、自前とImVisibleの信号macro F1も低かった。軽量デコーダーの採否には、学習済みTFLiteでの精度・容量と実機速度を確認する。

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

The nine new GT/raw trials completed 100 epochs each. The tables above report three-seed PyTorch test means on 1,074 in-house images and 1,044 ImVisible images. Checksums of all 12 selected checkpoints matched the validation records. TFLite conversion and evaluation of the new trained models and phone measurements are pending. The initialized model with both replacements exported successfully (6.92 MiB FP32 and 3.48 MiB FP16).

## Interpretation

EfficientNet-B0 with the lightweight decoder is the leading size–accuracy candidate. It uses 30.9% fewer inference parameters and improves 2–5 m RMSE in all three paired seeds (4.31 cm on average). Direct angle MAE improves by 0.139°, while two-point angle MAE increases by 0.185° on average. Predicted entrance MAE stays near 0.93 m. In-house and ImVisible macro F1 decline by 0.0010 and 0.0048 respectively, while in-house Green precision and recall rise. Both MobileOne variants have higher two-point angle MAE and lower signal macro F1 than the shared winner. The deployment decision requires trained TFLite accuracy, size, and measured latency on the target phone.
