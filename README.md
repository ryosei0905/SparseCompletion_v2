# 深度デコーダー前半だけの軽量化 / Coarse-stage lightweight depth decoder

Branch: `2026-12-23-depth-lightweight-hybrid-v1`

## 日本語

### 目的

4段すべてを軽量化した[既存モデル](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-lightweight-v1)はパラメータを減らしたが、角度と信号の精度が低下した。深度デコーダーの前半2段だけを軽量化し、後半2段を従来型に残すことで、容量と3タスクの精度の両立を調べる。同条件の[`main-only`基準モデル](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)を主対照とする。

### 方法

- EfficientNet-B0、入力解像度、共有ヘッド、学習損失は`main-only`と同じ。4段深度デコーダーの`up1`・`up2`だけを既存の軽量型ブロック（スキップ特徴の1×1投影と加算、深度方向3×3畳み込み、1×1畳み込み）へ置換する。`up3`・`up4`と最終深度ヘッドは従来型のまま。bboxとカメラ高さは出力・損失ともなし。
- 共有エンコーダー、信号・物体有無・4点のヘッド、および`up3`・`up4`の初期重みは同じseedの`main-only`と一致させる。変更箇所を前半2段に限定する。
- 共有`final`の同じ分割（train 3,727、valid 528、test 1,074枚）、100エポック、seed 42・43・44、FP32（TF32無効）、バッチ32。GT/pseudo × raw/canonicalから条件を選べる。深度欠損マスク、学習順、検証スコア、テスト指標を同条件の`main-only`に揃える。重みは検証セットで選ぶ。
- 保存済みの`main-only`と同じseedで比較する。既存の全4段軽量型の保存記録が同条件で確認できる場合は、それとも比較する。主な評価は2中点角度MAE、信号クラス別precision/recall/F1、2～5 m深度RMSE、入口距離誤差、パラメータ数。TFLiteと実機速度は学習後の別評価とする。

### 実行方法

CUDA、共有データ、`teacher-training`環境が必要。以下は**このブランチの作業ツリー**で実行する。引数なしは4条件すべて。学習開始は利用者が行う。

```powershell
.\START_DEPTH_LIGHTWEIGHT_HYBRID.cmd --verify
.\START_DEPTH_LIGHTWEIGHT_HYBRID.cmd --condition gt/raw
.\START_DEPTH_LIGHTWEIGHT_HYBRID.cmd --condition gt/raw pseudo/raw
.\START_DEPTH_LIGHTWEIGHT_HYBRID.cmd
```

`--verify`は学習しない事前照合。中断後は同じコマンドで再開できる。結果はメイン作業ツリーの`.local/depth_lightweight_hybrid_v1/<条件>/`に保存する。`SPARSECOMPLETION_PYTHON`と`--data-root`で環境やデータの場所を指定できる。

### 結果

未学習。事前確認では、モデルのパラメータ数は`main-only` 5,704,228、全4段軽量型 3,941,668、今回の前半2段軽量型 4,044,324（基準から29.1%減）だった。これはモデルの大きさだけの確認であり、精度・TFLite容量・実機速度の結果ではない。

### 考察

前半2段の置換でパラメータ数は大きく減るが、全4段軽量型との差は102,656個である。後半を従来型に戻すことで角度や信号が回復するかは、学習と同条件テストで確かめる必要がある。全4段軽量型の保存記録がない条件では、同モデルとの実測比較は保留する。

## English

### Purpose

The [fully lightweight four-stage decoder](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-09-depth-lightweight-v1) reduced model size but regressed in angle and signal metrics. Replace only the first two decoder stages to test whether keeping the later stages standard better balances size and three-task accuracy. Use the matched [`main-only` model](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) as the primary control.

### Method

- Preserve EfficientNet-B0, input resolution, shared heads, and main-only losses. Replace only `up1` and `up2` with the existing lightweight blocks: projected skip addition, depthwise 3×3 convolution, and 1×1 convolution. Keep `up3`, `up4`, and the depth output layer standard. Omit bbox and camera-height outputs and losses.
- With the same seed, preserve the main-only initialization of the shared encoder and heads and of `up3`/`up4`.
- Use the same `final` split (3,727 train / 528 validation / 1,074 test), 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, and batch size 32. Select any GT/pseudo × raw/canonical condition. Match the main-only depth mask, schedule, validation checkpoint score, and test metrics.
- Compare paired seeds with main-only and, when matching saved evidence exists, with the fully lightweight decoder. Evaluate midpoint-derived angle MAE, class-wise signal precision/recall/F1, 2–5 m depth RMSE, entrance-distance error, and parameter count. Evaluate TFLite and phone latency separately after training.

### Usage

Run the commands above from this branch's worktree. `--verify` checks prerequisites without training; no arguments select all four conditions. The user starts training manually. Outputs go to `.local/depth_lightweight_hybrid_v1/<condition>/` in the main checkout.

### Results

Not trained. Parameter counts verified before training: main-only 5,704,228; fully lightweight 3,941,668; proposed hybrid 4,044,324 (29.1% fewer than main-only). These counts are not accuracy, TFLite-size, or device-speed measurements.

### Discussion

Most of the parameter reduction comes from replacing the first two stages; the proposed model has only 102,656 more parameters than the fully lightweight decoder. Whether standard later stages recover angle or signal performance requires matched training and testing. No fully lightweight comparison is claimed where an archived same-condition run is absent.
