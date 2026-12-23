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

**GT/rawのみ学習・評価完了。** seed 42・43・44は各100エポックを完了。検証スコアで選んだepochは78・78・34で、同条件の`main-only`と同じ自前test 1,074枚で評価した。表は3 seed平均。全4段軽量型は保存済みの同条件結果を再利用した。

| 指標 | `main-only` | 全4段軽量型 | 前半2段軽量型 |
| --- | ---: | ---: | ---: |
| パラメータ数 ↓ | 5,704,228 | **3,941,668** | 4,044,324 |
| 2中点角度MAE (°) ↓ | **13.534** | 13.981 | 15.183 |
| 2～5 m画素深度RMSE (m) ↓ | 0.7453 | 0.7404 | **0.7390** |
| 2～5 m入口距離MAE (m) ↓ | 1.3907 | **1.2698** | 1.2747 |
| 全距離画素深度RMSE (m) ↓ | **2.7648** | 2.7847 | 2.8335 |
| 信号macro F1 ↑ | **0.9057** | 0.8911 | 0.8824 |
| Green precision / recall / F1 ↑ | 0.9268 / 0.7857 / 0.8487 | 0.9120 / 0.7381 / 0.8158 | 0.8566 / 0.7540 / 0.8013 |
| Red・No-Light→Green誤判定（3 seed合計）↓ | 8 | 9 | 16 |

前半2段軽量型のseed別角度MAEは12.768／13.973／18.807°。seed 44の悪化が大きい。2～5 m RMSEは0.7431／0.7433／0.7308 m、信号macro F1は0.9015／0.8828／0.8630。全seedで100エポック分の履歴・重みがあり、選定epochと評価用重みのSHA-256、test分割・件数、ソースハッシュを照合した。[main-onlyとのseed別比較](reports/depth_lightweight_hybrid_v1/gt_raw/comparison.csv)・[全4段軽量型との比較](reports/depth_lightweight_hybrid_v1/gt_raw/against-lightweight/comparison.csv)・[クラス別テスト結果](reports/depth_lightweight_hybrid_v1/gt_raw/test_results.csv)。他の3教師条件、TFLite、実機速度は未評価。

### 考察

後半を従来型に戻しても、全4段軽量型から角度MAEは1.20°、信号macro F1は0.0086悪化した。近距離深度RMSEは0.0014 m改善したが、入口距離MAEはほぼ同等。パラメータは全4段軽量型より102,656個（2.6%）多い。`main-only`に対しても角度と信号が悪化し、Red・No-Light→Green誤判定が倍増したため、現時点で採用しない。後半2段を従来型にしただけで角度や信号が回復するという仮説は、この結果では支持されない。実機速度は未測定であり、パラメータ数から速度向上は断定しない。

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

**GT/raw training and evaluation completed; the other three conditions are pending.** Seeds 42/43/44 completed 100 epochs each; validation selected epochs 78/78/34. On the same 1,074-image test, three-seed means for main-only / fully lightweight / proposed hybrid were: parameter counts **5,704,228 / 3,941,668 / 4,044,324**; two-midpoint angle MAE **13.534 / 13.981 / 15.183°**; 2–5 m pixel RMSE **0.7453 / 0.7404 / 0.7390 m**; predicted-entrance MAE **1.3907 / 1.2698 / 1.2747 m**; signal macro F1 **0.9057 / 0.8911 / 0.8824**. False Green predictions from Red or No-Light totaled **8 / 9 / 16** across seeds. Seed 44 hybrid angle MAE rose to 18.807°. Epoch histories, selected and evaluation checkpoint hashes, test split and source hashes passed verification. See the [paired main-only comparison](reports/depth_lightweight_hybrid_v1/gt_raw/comparison.csv), [fully lightweight comparison](reports/depth_lightweight_hybrid_v1/gt_raw/against-lightweight/comparison.csv), and [class-wise metrics](reports/depth_lightweight_hybrid_v1/gt_raw/test_results.csv). TFLite and device latency remain unmeasured.

### Discussion

Restoring standard later stages did not recover angle or signal performance: versus the fully lightweight model, hybrid angle MAE worsened by 1.20° and signal macro F1 by 0.0086. Its 2–5 m pixel RMSE improved by only 0.0014 m, while entrance MAE was nearly unchanged. The hybrid has 102,656 (2.6%) more parameters. Against main-only, both angle and signal worsened, and false Green predictions doubled; do not adopt this candidate. Parameter count alone cannot establish phone speed. A fully lightweight comparison is unavailable for the three untrained conditions.
