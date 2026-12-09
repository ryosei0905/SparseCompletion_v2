# TFLite変換 / TFLite export

学習済み選定重みから FP32 と FP16 の TFLiteを作成します。各実験のモデル定義を対応するローカルブランチから読み込み、検証で選定したエポックの保存済みテスト記録と重みのSHA-256を照合します。変換時に再学習は行いません。

Export FP32 and FP16 TFLite files from validation-selected checkpoints. The exporter loads the model definition from the matching local branch and checks each selected epoch against its saved test record and checkpoint digest.

## 起動 / Run

```powershell
# 現在の実験ブランチで保存済みの全条件・seed
.\START_TFLITE.cmd

# 条件・seedの指定
.\START_TFLITE.cmd --condition gt/raw pseudo/raw --seed 42

# ローカルの実験ブランチ一括
.\START_TFLITE.cmd --all-branches --workers 4

# 変換前に対象の選定重みを確認
.\START_TFLITE.cmd --all-branches --list
```

別ブランチを指定するには `--branch <branch>`、損失比較などの保存済みプロファイルを選ぶには `--profile <name>` を使います。各ブランチで学習済みかつテスト記録があるプロファイル・条件・seedを対象にします。対照を共有する場合は、元の学習ブランチの出力を参照してください。mainで引数を省略すると全実験ブランチが対象です。

Use `--branch <branch>` to select another local branch and `--profile <name>` to select a saved profile. Runs need the selected weights and their completed test records. Reused controls are exported under their original training branch. On main, omitting the branch selector exports every experiment.

## 環境と出力 / Environment and outputs

- 既定の変換環境は `sparsecompletion-v5-convert`。別環境は `SPARSECOMPLETION_CONVERTER` にPythonの絶対パスを設定します。確認済みの構成は PyTorch 2.5.1、TensorFlow 2.19.0、ONNX 1.17.0、ONNX Runtime 1.20.1、onnx2tf 1.28.2です。
- 選定記録と重みの既定ディレクトリは `.local`。別の場所は `--local`、画像マニフェストは `--manifest`、出力ルートは `--output` で指定します。出力の既定は `.local/tflite_v2/<branch>/<run>/seed_<seed>/` です。出力と検証記録が一致するペアは再実行時に再利用します。
- TFLite入力は縦512 × 横256のNHWC、RGB float32、値域0～1。FP16は重みを半精度に格納する形式です。信号のクラス順は No-Light、Green、Red。出力の名前と形状は `tflite_report.json` に記録し、モデルに応じて4点・中点・角度ベクトル・bbox・高さの有無が変わります。canonicalの4点はアプリでもcanonicalとして扱います。
- 3クラス各1枚の検証画像で、PyTorchとONNXの整合、TFLiteの呼び出し、出力形状、有限値、FP32の深度以外の数値誤差、FP16テンソルの有無を確認します。深度出力差は最大値と各画像のP99を計測し、最大5 cmまたは各画像のP99で1 cmを超えたモデルにフラグを付けます。FP16でもPyTorchとの差と信号クラスの一致件数を記録します。

The converter uses the existing `sparsecompletion-v5-convert` environment or the Python specified by `SPARSECOMPLETION_CONVERTER`. Outputs are stored under `.local/tflite_v2` with one FP32 file, one FP16 file and a JSON verification report per checkpoint. The report lists named outputs, shapes, and conversion errors on three validation images. Input is float32 in both files. Smartphone benchmarks and full test-split evaluation are separate from this export.

## 保存したTFLiteのテスト評価 / Full test evaluation

```powershell
# All recorded exports, both precisions
.\START_TFLITE_TEST.cmd

# Example selection
.\START_TFLITE_TEST.cmd --branch 2026-12-09-depth-lightweight-v1 --condition gt/raw --seed 42 --precision fp32 fp16
```

変換済みの全モデルを、自前の固定テスト 1,074 枚で評価します。ImVisible v1・v2は別に外部テスト1,044枚でも信号を評価します。PyTorch時と同じセンサ深度、点順、角度の定義を使い、信号のクラス別指標、長さ別の角度MAE、距離帯別RMSE、入口距離MAE・P90を記録します。出力を持たない指標には値を付けません。対応するPyTorch指標が保存されている場合は差分を併記します。

保存先は `.local/tflite_test` です。試行単位の `test_comparison.csv` と条件別平均の `test_mean_by_condition.csv` を生成します。同じコマンドで、照合済みの完了結果から再開できます。 `--workers` で同時評価数、 `--threads` でTFLiteのモデルごとのCPUスレッド数を選択できます。

The evaluator scores every recorded export on the 1,074-image in-house test. The ImVisible branches also use the separate 1,044-image external test for signal classification. Per-run and condition-level summaries are saved in `.local/tflite_test`. Matching completed results are reused on rerun.
