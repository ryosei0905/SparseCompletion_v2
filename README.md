# 4段軽量モデルのTFLite量子化比較 / TFLite quantization of the four-stage lightweight model

## 第一候補の入手先 / Recommended FP16 download

アプリに載せる第一候補は[4段軽量FP16・seed 44・epoch 87](https://github.com/ryosei0905/SparseCompletion_v2/blob/2026-12-15-integrated-tflite-models-v1/models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp16.tflite)。学習は[モバイル比較ブランチ](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1)、ダウンロードは[配布ブランチ](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-tflite-models-v1)から。この量子化比較ブランチで使う入口は [`START_TFLITE_QUANTIZATION.cmd`](START_TFLITE_QUANTIZATION.cmd)、変換処理は [`tflite_quantization.py`](tflite_quantization.py)、評価処理は [`evaluate_branch_tflite.py`](evaluate_branch_tflite.py)。生成したモデルと評価ファイルは[実行方法](#実行方法--usage)に示した `.local` の保存先を参照。

The recommended app asset is the [four-stage lightweight FP16 export, seed 44, epoch 87](https://github.com/ryosei0905/SparseCompletion_v2/blob/2026-12-15-integrated-tflite-models-v1/models/recommended/efficientnet-b0-lightweight-depth-gt-raw-seed-44-fp16.tflite) from the distribution branch. For the quantization comparison, start with the launcher, then consult the conversion and evaluation scripts linked above. Local outputs are listed under [Usage](#実行方法--usage).

## 目的 / Purpose

[4段軽量デコーダーを使う統合モデル](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1)を固定し、スマホ向けの容量削減と信号・角度・近距離深度への影響を測る。中間値にINT16を使う価値を、FP16とINT8を含む3形式で比較する。

Compare storage and task metrics for the same selected checkpoints in FP16, INT8 with INT8 activations, and INT8 with INT16 activations.

## 方法 / Method

| 指定 / Profile | 重み / Weights | 主な中間値 / Main activations | 入出力 / I/O |
| --- | --- | --- | --- |
| `fp16` | FP16 | 浮動小数点 / Floating point | FP32 |
| `int8` | INT8 | INT8 | FP32 |
| `int8-int16` | INT8 | INT16 | FP32 |

- GT/rawのEfficientNet-B0＋4段軽量デコーダーを使用。seed 42・43・44、検証選定エポック76・57・87。FP16は既存ファイルを照合して再利用し、整数量子化版は同じ選定重みのFP32 TFLiteから作る。
- 両量子化版で訓練画像96枚（Red・Green・No-Light各32枚、抽出seed 42）を校正に使う。RGBを横256×縦512に整え、FP32の0〜1で渡す。
- 深度出力のSoftplus内部はFP32を使う。指数関数の後に量子化すると、検証画像で数mの深度差が出たため。変換後の実際の演算型、FP32演算と入出力の名前・形状は各ファイルの変換レポートに記録する。 [Googleの量子化ガイド](https://developers.google.com/edge/litert/quantization/model_optimization)
- 自前1,074枚で全タスク、目視済みImVisible 1,044枚で信号を評価する。PC計時はTFLite CPU・4スレッドで1枚ずつ呼び出し、先頭10枚を除く。

The two quantized variants use the same FP32 parent export and 96 training images for calibration, with 32 per signal class. Preserve FP32 input and output tensors and the float depth Softplus. Quantizing inside the Softplus caused large errors on validation samples. Both variants use quantized convolutions and fully connected layers. The reports record the actual operator precisions. Evaluate on the fixed 1,074-image in-house test and the 1,044-image reviewed ImVisible signal test.

## 実行方法 / Usage

既存の変換用Conda環境を使う。新しい環境で量子化用の追加パッケージを準備する場合は、共有チェックアウトの実験フォルダにインストールする。このPCでは準備済み。

```powershell
$python = $env:SPARSECOMPLETION_CONVERTER
if (!$python) { $python = Join-Path $env:USERPROFILE 'anaconda3\envs\sparsecompletion-v5-convert\python.exe' }
$workspace = Split-Path (git rev-parse --path-format=absolute --git-common-dir) -Parent
$target = Join-Path $workspace '.local\integrated_tflite_quantization_v1\quantizer_deps'
& $python -m pip install --no-deps --target $target 'litert-quantizer==0.12.0' 'ai-edge-litert==2.4.1' 'immutabledict==4.3.1' 'litert-lm-builder==0.20.1'
```

```powershell
.\START_TFLITE_QUANTIZATION.cmd --verify
.\START_TFLITE_QUANTIZATION.cmd
.\START_TFLITE_QUANTIZATION.cmd --precision int8 int8-int16 --export-only
.\START_TFLITE_QUANTIZATION.cmd --precision int8-int16 --seed 42
```

引数なしで3形式×3 seedを変換・評価する。`--verify` は元のエクスポートと選定・分割記録を照合する。`--export-only` は変換と入出力の検証まで。GT/rawの元のFP32・FP16ファイル、変換レポート、選定記録と共有データが必要。

Run from this branch's checkout. With no arguments the launcher compares all three formats for seeds 42, 43 and 44. Pass multiple formats with `--precision`. The original GT/raw exports, selection records and shared dataset must be available.

| 保存先 / Output | ファイル / Files |
| --- | --- |
| `.local/integrated_tflite_quantization_v1/exports/seed_*` | `multitask_fp16.tflite`、`multitask_int8.tflite`、`multitask_int8-int16.tflite`、`tflite_report.json` |
| `.local/integrated_tflite_quantization_v1/test` | `test_comparison.csv`（seed別）、`test_mean_by_condition.csv`（平均）、各モデルのJSON |

## 結果 / Results

GT/raw・3 seed。3形式すべてを生成し、合計9ファイルで入出力と推論時の有限値を確認した。3 seedとも、通常畳み込み77・深さ方向畳み込み20・全結合6で、指定したINT8重みとINT8またはINT16の中間値を確認した。FP16とINT8は自前1,074枚とImVisible 1,044枚の全テストを完了。INT16中間値版は出力検証と12枚の短時間計測まで実施した。

| 指標 / Metric | FP16 | INT8 | 重みINT8・中間INT16 |
| --- | ---: | ---: | ---: |
| 容量 / Size (MiB) | 7.58 | 4.63 | 4.75 |
| 2点角度MAE / Two-point angle MAE (°) | 8.304 | 25.109 | 未評価 / Pending |
| 直接角度MAE / Direct angle MAE (°) | 6.331 | 14.972 | 未評価 / Pending |
| 2〜5 mの画素深度RMSE / Near pixel RMSE (m) | 0.6901 | 0.9189 | 未評価 / Pending |
| 2〜5 mの入口距離MAE / Near entrance MAE (m) | 0.9332 | 2.4756 | 未評価 / Pending |
| 自前信号macro F1 / In-house signal macro F1 | 0.9342 | 0.8721 | 未評価 / Pending |
| ImVisible信号macro F1 / ImVisible signal macro F1 | 0.9200 | 0.8936 | 未評価 / Pending |
| PC推論中央値・自前テスト / CPU median invoke, full test (ms) | 9.86 | 6.22 | 未計測 / Pending |
| PC推論中央値・検証12枚 / CPU median invoke, 12 validation frames (ms) | 9.22 | 6.06 | 538.30 |

PCはWindows、AMD Ryzen 7 9700X、TensorFlow 2.19.0のTFLite、4スレッド。短時間計測は同じ検証12枚（各クラス4枚）を使い、ウォームアップ3回を除いた。表はseedごとの値の平均。各モデルの校正・変換記録、全テストのクラス別指標と短時間計測はローカルの実験フォルダに保存した。単体テスト38件が通過した。

All nine artifacts passed CPU invocation and finite-output checks. FP16 and INT8 were evaluated on both complete test sets. INT8/INT16 was exported for all three seeds and timed on twelve validation images. Full held-out INT8/INT16 accuracy remains pending. Table values are means across seeds. CPU timing used TensorFlow 2.19.0 on a Ryzen 7 9700X with four threads. The short benchmark excluded three warmup calls. All 38 unit tests passed.

## 考察 / Interpretation

INT8では容量が38.9%減り、PCでの推論も短くなった。2点角度MAEは16.805°増え、2〜5 mの入口距離MAEは1.542 m増えた。自前信号のGreen再現率は87.30%から69.05%に低下した。この変換設定では3タスクの精度を重視してFP16を採用候補に残す。

INT16中間値版も約37%小さい。PCの短時間計測では538.30 ms/枚で、全件評価は3 seedで約1時間かかる見込み。全件評価は `--precision int8-int16` で個別に実行できる。スマートフォンでの速度は端末で確認する。

INT8 reduced storage by 38.9% and shortened CPU inference. The two-point angle, near entrance distance and in-house Green recall regressed. FP16 remains the deployment candidate for this comparison. INT8/INT16 reduced storage by about 37%. It took 538.30 ms per image in the short CPU benchmark, which suggests about one hour for full evaluation across three seeds. The launcher can run its full tests separately. Runtime on a smartphone remains unmeasured.
