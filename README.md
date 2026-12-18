# 深度デコーダーへの色相の追加 / Circular hue for monocular depth

[日本語](#日本語) | [English](#english)

## 日本語

### 目的

RGBを共有エンコーダーに入力したまま、深度デコーダーに色相を渡すと、横断歩道入口の距離推定が改善するかを調べます。[V1の彩度・明度実験](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-hsv-fusion-v1#結果)のGT/rawでは、2〜5 mの画素RMSEは0.7453→0.7241 m、正解入口位置での深度MAEは0.7424→0.8105 mでした。

### 方法

| 構成 | 深度デコーダーの補助入力 | 学習 |
| --- | --- | --- |
| RGB `main-only`（bbox・高さなし） | なし | 同条件・同seedの選定重みを再利用 |
| RGB＋S・V（V1） | 彩度と明度の2チャネル | 保存済みの同条件の選定重みを再利用 |
| RGB＋S・V・H（V2） | S、V、S×cos(H)、S×sin(H)の4チャネル | 新たに学習 |

色相Hは1周を2πラジアンとし、赤付近の折り返しを連続に扱います。彩度を掛けるため、灰色などで彩度がゼロなら色相の2チャネルもゼロです。横256×縦512のRGBから4チャネルを計算し、最後の深度デコーダー特徴の横128×縦256に合わせます。残差の1×1畳み込みはゼロ初期化で、RGB対照に128、V1に64パラメータを加えます。

`main-only` と同じ `final` 分割（学習3,727枚・検証528枚・テスト1,074枚）、センサ欠損マスク、EfficientNet-B0、損失、学習順を使います。各条件は100エポック、seed 42・43・44、FP32、バッチ32枚です。重みは従来どおり検証データの3タスクのスコアで選びます。

入口距離の主指標は、2〜5 mの対象について、推定した手前側2点の中点周辺（最大9×9画素）の深度中央値を使うMAEとP90です。センサ正解はすべてのモデルについて同じ正解入口位置で取ります。正解入口位置から読む深度誤差、距離帯別の画素RMSE、2中点角度MAE、信号のクラス別precision・recall・F1も保存します。canonicalでは評価時のアノテーションで点の順を対応させ、各モデルとも同じラベル付き対象を評価します。この入口指標は検証スコアでの重み選定に使いません。

### 学習手順

既存のCUDA対応 `teacher-training` 環境と[共有データ](DATA_LAYOUT_JA.md)を使います。このブランチの作業フォルダでPowerShellを開いてください。

```powershell
.\START_DEPTH_HSV_FUSION.cmd --verify --condition gt/raw
.\START_DEPTH_HSV_FUSION.cmd --condition gt/raw
.\START_DEPTH_HSV_FUSION.cmd --condition gt/raw pseudo/raw
.\START_DEPTH_HSV_FUSION.cmd
```

`--condition` は `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` から複数指定できます。引数なしは4条件を順に実行し、計12学習です。GT/rawではRGBとV1の両対照を再評価します。ほかの条件もV1の完了結果があれば自動で比較に追加します。V1完了後にコマンドを再実行すると保存済みV2重みを再利用します。

保存先は共有リポジトリの `.local/depth_hsv_fusion_v2/<条件>/` です。各エポックの重み、検証履歴、選定重み、テスト結果と `comparison.csv`／`comparison.json` を保存します。

### TFLite変換

学習済み重みを[既存のFP32・FP16用変換手順](TFLITE_EXPORT.md)で出力できます。モデルはRGB画像1枚を受け取り、S・V・Hはグラフ内で計算します。

```powershell
$repo = Split-Path -Parent (git rev-parse --path-format=absolute --git-common-dir)
.\START_TFLITE.cmd --local (Join-Path $repo '.local') --condition gt/raw
```

### 結果

全4条件の事前照合、単体テスト6件、実画像でのGT/raw・pseudo/canonicalのCUDA更新1回と重みの再読み込みを確認しました。一時重みをFP32・FP16のTFLiteに変換し、検証画像3枚でPyTorchとの出力比較も実施しました。本学習・テスト評価・端末計測は未実施です。

### 考察

V1とV2を揃えて比較すると、S・Vに色相を加えた分の変化を測れます。採用判断では推定入口のMAE・P90を優先し、角度と青・赤の信号指標も確認します。スマートフォンで使う場合は色相計算を含めたTFLiteの処理時間も測定します。

## English

### Purpose

Test whether circular hue features in the depth decoder improve entrance-distance estimation. In [the V1 GT/raw comparison](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-17-depth-hsv-fusion-v1#results), S/V fusion reduced 2–5 m pixel RMSE from 0.7453 to 0.7241 m, while increasing annotated-entrance MAE from 0.7424 to 0.8105 m.

### Method

The shared encoder uses a single 256×512 RGB image. V2 adds S, V, S×cos(H), and S×sin(H) to the last depth decoder feature map through a zero-initialized 1×1 residual convolution. H wraps over one turn in radians. The module has 128 weights compared with 64 in V1. RGB and V1 use their saved validation-selected weights for the matched condition and seed.

Keep the `main-only` dataset, sensor mask, backbone, losses, schedule, and validation checkpoint score. Use 100 epochs per condition, FP32, batch size 32, and seeds 42, 43, and 44. Report 2–5 m entrance MAE and P90 at predicted and annotated entrance positions, pixel depth metrics, point-angle MAE, and class-wise signal precision, recall, and F1. Compare against the same sensor target at the annotated entrance for all models. The predicted-entrance evaluation uses annotated object slots; canonical runs use the annotation permutation for evaluation. Entrance metrics do not affect checkpoint selection.

### How to run

Follow [the PowerShell commands](#学習手順) in the worktree. Pick one or more GT/pseudo × raw/canonical conditions. Without arguments the launcher runs all four sequentially. It only trains V2, saves outputs under `.local/depth_hsv_fusion_v2/<condition>/`, and uses any completed matched V1 runs. The branch is registered with the [FP32 and FP16 exporter](#tflite変換).

### Results

Preflight passed for all four conditions. Six unit tests passed. Real-image smoke checks covered one CUDA update and checkpoint reload for GT/raw and pseudo/canonical, and PyTorch/TFLite comparison on three validation images after temporary FP32 and FP16 exports. Full training, test evaluation, and device benchmarks are pending.

### Discussion

The matched V1 comparison measures the effect of adding the hue representation to S/V. Assess it by predicted-entrance MAE and P90, angle error, and Green/Red performance. Measure TFLite latency on the target phone, including hue calculation, before deployment.
