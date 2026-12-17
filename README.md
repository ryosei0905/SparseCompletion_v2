# 4段軽量モデルのTFLite量子化比較 / TFLite quantization of the four-stage lightweight model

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

元の3 seedと校正データを照合した。比較評価は実行中。

The three archived seeds and calibration inputs were verified. The paired tests are in progress.

## 考察 / Interpretation

採用の判断には、信号のクラス別指標、角度、画素深度と入口距離、容量と処理時間を用いる。実機の処理時間は同じ端末・同じ入力で別途比較する。

Compare class-wise signal metrics, angle, pixel depth and entrance distance along with file size and runtime. Measure target-device latency separately with matched inputs.
