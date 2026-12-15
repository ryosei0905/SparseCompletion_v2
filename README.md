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

GT/rawの `baseline` は共通1位の既存学習（構成ID `225dc4fbfc54de6f1c47`）。自前テストは1,074枚、ImVisibleテストは1,044枚。表は3 seed平均のTFLite評価で、新しい3構成の本学習とテストは開始待ち。

| 形式 | 容量 | 2点角度MAE | 直接角度MAE | 2〜5 m RMSE | 自前信号macro F1 | ImVisible macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 21.79 MiB | 8.110° | 6.473° | 0.7331 m | 0.9352 | 0.9247 |
| FP16 | 10.96 MiB | 8.108° | 6.473° | 0.7334 m | 0.9352 | 0.9244 |

[保存済みのTFLite評価一覧](https://github.com/ryosei0905/SparseCompletion_v2/blob/main/TFLITE_RESULTS.md)

初期化した `encoder-decoder` は6出力を保ったままFP32 6.92 MiB・FP16 3.48 MiBに変換できた。FP16の容量は上表の共通1位より約68%小さい。学習後の精度と処理時間は今後計測する。

## 考察と採用判断

従来のエンコーダー・デコーダー単独比較と共通1位では学習条件が異なる。今回の2×2ではエンコーダーだけ、デコーダーだけ、両方を変更した結果を同じ対照に照合し、組み合わせで精度が落ちるかも確認する。

容量に加え、TFLiteでクラス別precision・recall・F1、2点角度と直接角度のMAE、2〜5 m深度RMSEを確認する。主指標が対照と同等以上で小さい構成を優先し、指標間にトレードオフがあればseedごとの差も併記する。PCのCPU時間は同一設定の中央値・P90を比較する。スマートフォンの速度は対象端末で計測する。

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

The first table of results records the known FP32 and FP16 baselines for GT/raw from the shared winner. An initialized model with both replacements exported successfully with all six outputs (6.92 MiB FP32 and 3.48 MiB FP16). Accuracy and latency of the modified architectures still require training and evaluation.

## Interpretation

The previous isolated branch results motivate the choice of components. The matched factorial comparison measures their effects on the same integrated training protocol, including whether the changes interact. Compare file size, TFLite latency, class-level signal results, angle MAE and 2–5 m depth RMSE. Prefer a smaller model that matches or improves the primary metrics and report seed-level differences and trade-offs. Measure deployment speed on the target phone.
