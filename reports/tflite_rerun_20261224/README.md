# TFLite再変換・再評価 / TFLite re-export and re-evaluation

## 目的 / Purpose

2026-12-24の一括評価で見つかった、評価用ソースの不一致とFP16深度出力差を確認するため、保存済みの採用重みを新しい出力先で再変換し、固定テストで再評価した。学習と重み選定は行っていない。

Re-export the previously selected checkpoints to a fresh directory and re-evaluate them on the fixed tests. This checks the former temporary-source mismatch and the FP16 depth-output differences. No training or checkpoint reselection was performed.

## 方法 / Method

- 41ブランチ、105実験条件、315採用重み。各重みからFP32・FP16 TFLiteを1本ずつ作成した。FP16は重みを半精度に変換し、入力・出力はFP32とした。
- 変換前に、採用エポック、重みSHA-256、学習時のモデル定義ハッシュを照合した。入口距離の特殊な評価コードも、学習時のソースハッシュに一致する版を使った。
- PyTorchとTFLiteの画素別深度差は、信号3クラスから各1枚の検証画像で確認した。警告条件は「最大絶対差 > 0.05 m、または画像ごとの99パーセンタイルの最大値 > 0.01 m」。これは変換確認用の閾値であり、アプリの採用基準ではない。
- 全モデルを自前`final`テスト1,074枚で再評価した。外部信号テストの記録がある条件はImVisibleテスト1,044枚も評価した。前回と同じテスト集合・指標・採用重みで比較した。
- アプリやスマートフォン上の処理時間は今回測定していない。

The conversion covers 41 branches, 105 runs and 315 selected checkpoints, producing 315 FP32 and 315 FP16 models. Selection locks, checkpoint hashes and model-source hashes were checked before export. Every model was evaluated on the same 1,074-image in-house final test; eligible signal models were also evaluated on 1,044 ImVisible images. The three-image PyTorch comparison used the same depth-difference threshold as the previous export. No phone latency was measured.

## 結果 / Results

| 確認項目 / Check | 結果 / Result |
| --- | ---: |
| 変換とテストが完了したモデル / Models exported and tested | 630 / 630 |
| 前回とバイナリが同一 / Bit-identical to prior file | 576 / 630 |
| 前回と異なるバイナリ / Different binary | 54 / 630 |
| 前回との主要指標の最大差 / Largest difference in reported key metrics | 0 |
| 学習時ソースのハッシュ不一致 / Training-source hash mismatches | 0 |
| 3枚で深度差の警告が出たFP32 / FP32 depth flags | 1 / 306 |
| 3枚で深度差の警告が出たFP16 / FP16 depth flags | 304 / 306 |

「主要指標」は全体深度RMSE、2～5 m深度RMSE、2中点角度MAE、直接角度MAE、自前・外部信号macro F1、入口距離MAEで、記録のある項目を比較した。54本はファイルのSHA-256が異なるが、上記のテスト指標は前回と一致した。入口距離を直接出す9重みには深度マップ出力がないため、深度差の分母306本から除外した。

The key metrics compared where available were overall and 2–5 m depth RMSE, point-derived and direct angle MAE, in-house and external signal macro F1, and entrance-distance MAE. The 54 nonidentical binaries nevertheless reproduced the saved test metrics. Nine direct entrance-distance models have no dense depth output and are excluded from the 306-model depth check.

**前回の記述の訂正:** 旧集計の「FP16で154/315本に警告」は、残る161本が「警告なし」ではなく**未記録**だった。今回、深度マップを出す306本すべてを同じ条件で確認し、304本で警告が出た。再変換によって新たに大半のモデルが悪化したことを意味しない。

**Correction to the previous wording:** The old table had 154 FP16 flags and 161 blank flag fields. Blank did not mean a passed check. The new export applied the same check to all 306 models with dense depth and flagged 304 of them. This does not establish that the new conversion worsened those models.

## アプリ候補モデルの全テスト画素照合 / Full-test spatial check of the candidate

`2026-12-15-integrated-mobile-comparison-v1`のEfficientNet-B0＋4段軽量深度デコーダー、GT/raw、seed 44を対象に、自前テスト1,074枚でPyTorchとTFLiteの深度マップを直接比較した。次の値は**モデル間の出力差**であり、センサ正解値に対する深度推定誤差ではない。

| 比較領域 / Region | FP32平均絶対差 | FP16平均絶対差 | FP16 RMSE | FP16で差が5 cm超の画素 |
| --- | ---: | ---: | ---: | ---: |
| 全画素（1.408億） / All pixels | 0.000010 m | 0.00766 m | 0.02474 m | 2.652% |
| センサ深度2～5 mの有効画素（3,438万） / Valid sensor 2–5 m | 0.0000017 m | 0.00123 m | 0.00398 m | 0.109% |

FP16とPyTorchの最大差は全画素で2.104 m、センサ深度2～5 mの有効画素で0.337 mだった。近距離の大半の画素では差が小さい一方、局所的な差は残る。3 seed平均の正解値に対する2～5 m深度RMSEはFP32が0.69004 m、FP16が0.69006 mであった。角度MAEと信号macro F1を含む詳細はCSVを参照する。スマートフォンでの精度や遅延は別途実測が必要である。

For the selected B0/light-decoder GT/raw seed-44 model, the FP16-to-PyTorch difference was small on most valid 2–5 m sensor pixels, but local outliers remain. Across three seeds, the ground-truth 2–5 m RMSE was 0.69004 m for FP32 and 0.69006 m for FP16. This spatial check does not substitute for app or device testing.

## ファイル / Files

- [全モデルの指標と前回との差 / Per-model metrics and prior deltas](model_metrics.csv)
- [実験条件ごとの平均 / Means by run and format](run_means.csv)
- [全件監査 / Complete audit](summary.json)
- [候補モデルの画素別照合 / Candidate spatial check](recommended_spatial_check.json)
- [実行した変換・評価コード / Conversion and evaluation scripts](scripts/)

新しいTFLite本体は、同じPCの`C:\Users\user\src\py\my\SparseCompletion_v2\.local\tflite_rerun_20261224\scalar_retry\exports\`に保存した。GitHubには容量の大きい630本のバイナリを含めず、この記録を公開する。コード中の絶対パスと学習データへの参照は、このPCの実行環境を示す。

The newly exported model binaries remain in the local `.local/tflite_rerun_20261224/scalar_retry/exports/` directory. The report and scripts are published without the 630 large model binaries. Absolute paths in the scripts document the execution environment and need adaptation elsewhere.

旧保存先にあった対応する630本は、採用重みとファイルのSHA-256を照合してから削除し、9.386 GiBを空けた。新しい630本と学習済み重みは残している。今回の採用重み一覧にない旧TFLite 104本は照合対象外のため残した。テスト画像キャッシュは新しい保存先へ移動した。整理後に全630本の監査を再実行し、エラー0件を確認した。[整理の集計](cleanup_summary.json)。

After verifying checkpoint identities and file hashes, 630 corresponding old model files were removed, reclaiming 9.386 GiB. The fresh 630 files and training checkpoints remain. Another 104 old TFLite files were outside this selected-checkpoint inventory and were retained. The test cache was moved to the fresh directory. A post-cleanup audit of all 630 new models reported zero errors. [Cleanup summary](cleanup_summary.json).
