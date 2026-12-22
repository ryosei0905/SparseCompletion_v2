# 深度デコーダーの拡張畳み込み / Dilated depth decoder

Branch: `2026-12-22-depth-dilated-decoder-v1`

## 日本語

### 目的

保存済みの[`main-only`対照](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と比べ、深度デコーダーの低解像度側で参照範囲を広げると、2～5 mの深度誤差と横断歩道入口の距離誤差がどう変わるかを調べる。dilationは直接的な軽量化ではないため、推論時間も測定して採否を判断する。

### 方法

- 対照は`2026-12-01-auxiliary-task-ablation-v1`の同条件`main-only`。保存済みの検証選定重み・テスト結果・学習プロトコルを照合して使用し、再学習しない。
- 新構成は**最初の2つのアップ段**（`up1`、`up2`）にある**1つ目の3×3畳み込みのみ**`dilation=2, padding=2`にする。後段`up3`、`up4`と、各段2つ目の畳み込みは`dilation=1`のまま。全層`stride=1`を維持する。3×3の重みと出力形状は変わらない。
- エンコーダーはEfficientNet-B0、深度デコーダーは従来型4段、出力は深度・信号状態・物体有無・横断歩道4点。bboxとカメラ高さは出力・損失ともになし。角度は推定4点の手前・奥の中点から評価時に計算する。画像拡張、ImVisible追加、角度補助損失、深度損失の変更は行わない。
- データは共有`final`の同一分割（train 3,727、valid 528、test 1,074）。各条件は100エポック、seed 42／43／44、FP32（TF32無効）、自前画像32枚／更新。深度教師のGT／pseudoと点順のraw／canonicalを選べる。保存済み`main-only`と同じ損失、欠損深度マスク、最適化、学習順、検証スコア、テスト指標を用いる。
- 重みは**検証セット**で選ぶ。テストセットで重みやdilation率を選ばない。対照と新構成の同じseed・同じ教師条件を比較する。新構成の実験コードと対照の保存済み重み・プロトコルを確認してから実行する。

### 実行方法

CUDAと共有データ、`teacher-training` Conda環境が必要。起動ファイルはメイン作業ツリーを自動検出し、そこにある`.local`から対照を読み、新構成を`.local/depth_dilated_decoder_v1/`へ保存する。別の環境は`SPARSECOMPLETION_PYTHON`、別のデータディレクトリは`--data-root`で指定できる。**学習開始は利用者が行う。**

```powershell
# このブランチのworktreeで実行する。以下は学習しない事前確認。
.\START_DEPTH_DILATED_DECODER.cmd --verify --condition gt/raw

# GT/rawの新構成を学習・評価する（3 seed × 100エポック）。
.\START_DEPTH_DILATED_DECODER.cmd --condition gt/raw

# 複数条件を続けて実行する。
.\START_DEPTH_DILATED_DECODER.cmd --condition gt/raw pseudo/raw

# 引数なしは4条件すべて（最大12 seed試行）。
.\START_DEPTH_DILATED_DECODER.cmd
```

中断後は同じブランチ・同じコマンドで再開する。完了済み条件は検証のうえ再利用する。条件別の`test_results.csv`・`test_summary.json`と、対照との差を示す`comparison.csv`・`comparison.json`を`.local/depth_dilated_decoder_v1/<条件>/`に出力する。

### 結果

**未学習・未評価。** 保存済み対照と4条件の事前照合が通過した。モデルの重み形状・初期値の一致、出力形状、勾配、dilation設定に関する2件の単体・スモークテストが通過した。精度、TFLiteの実行時間、スマートフォンFPSの改善は現時点で主張しない。

### 考察

3×3畳み込みの重み数と出力サイズは変わらないため、dilationだけでモデルが小さくなるとは想定しない。深度の参照範囲が広がる一方、細い白線や入口境界の情報が弱まる可能性がある。学習後は2～5 m深度RMSE、距離帯別RMSE、角度MAE、クラス別信号precision／recall／F1を同条件の`main-only`と比較する。速度はTFLiteへ変換した同一端末・同一前処理で判断する。

## English

### Purpose

Test whether a wider receptive field in the coarse half of the depth decoder improves depth at 2–5 m and the crosswalk-entrance distance, using the saved same-condition [`main-only` control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1). Dilation is not assumed to make the model smaller or faster.

### Method

- Change only the first 3×3 convolution in `up1` and `up2` to `dilation=2, padding=2`. Keep the second convolution in those blocks and both convolutions in `up3` and `up4` at dilation 1. Keep stride 1, all four skip connections, parameter shapes, and output resolution.
- Keep EfficientNet-B0, the original four-stage decoder, all main-only heads and losses, the original missing-depth mask, data, optimization, training order, and validation-based checkpoint score. Do not add bbox or camera-height heads, augmentation, ImVisible supervision, or geometry losses.
- Use the same `final` split (3,727 training / 528 validation / 1,074 test images), 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, and 32 local training images per update. Support `gt/raw`, `gt/canonical`, `pseudo/raw`, and `pseudo/canonical`. Compare each candidate to its saved control with the same seed and condition. The held-out test set is used only after validation selects the checkpoint.

### Usage

Run `START_DEPTH_DILATED_DECODER.cmd` from this branch's worktree. It finds the main repository's `.local` controls and saves this experiment under `.local/depth_dilated_decoder_v1/`. Set `SPARSECOMPLETION_PYTHON` for a different Conda interpreter or pass `--data-root` for a different shared dataset. The user starts training manually.

```powershell
.\START_DEPTH_DILATED_DECODER.cmd --verify --condition gt/raw
.\START_DEPTH_DILATED_DECODER.cmd --condition gt/raw
.\START_DEPTH_DILATED_DECODER.cmd --condition gt/raw pseudo/raw
.\START_DEPTH_DILATED_DECODER.cmd  # all four conditions
```

Rerun the same command on the same branch to resume. Completed matching conditions are reused after verification. Per-condition test results and paired control differences are written under the experiment directory.

### Results

**Training and test evaluation are pending.** All four control preflight checks passed. Two unit/smoke tests passed for unchanged weight shapes and initialization, output shape, gradient flow, and dilation settings. No accuracy, TFLite latency, or phone FPS improvement is claimed yet.

### Discussion

The 3×3 weight count and output shapes are unchanged, so dilation alone is not expected to reduce the model size. A wider receptive field may help depth context, while thin markings and entrance boundaries may worsen. Compare near-depth and distance-band RMSE, point-angle MAE, and signal precision/recall/F1 against the matched control. Measure runtime on the same phone after TFLite export.
