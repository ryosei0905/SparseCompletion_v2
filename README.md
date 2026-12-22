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

**GT/rawのみ学習・評価完了。** seed 42／43／44の各100エポックを完了し、検証スコアで選ばれたepochは88／69／61。対照の選定epochは72／69／79。両構成とも同じ自前test 1,074枚で評価した。以下は3 seedの平均で、括弧内は新構成−対照。

| 指標 | `main-only`対照 | dilation | 差 |
| --- | ---: | ---: | ---: |
| 2中点由来の角度MAE (°) ↓ | 13.534 | 13.722 | +0.188 |
| 短い中心線を除いた角度MAE (°) ↓ | 11.885 | 12.170 | +0.285 |
| 2～5 mの画素深度RMSE (m) ↓ | 0.7453 | 0.7277 | −0.0176 |
| 全距離の画素深度RMSE (m) ↓ | 2.7648 | 2.7763 | +0.0114 |
| 信号macro F1 ↑ | 0.9057 | 0.8874 | −0.0182 |
| Green precision / recall / F1 ↑ | 0.9268 / 0.7857 / 0.8487 | 0.9050 / 0.7460 / 0.8174 | −0.0217 / −0.0397 / −0.0313 |
| Red precision / recall / F1 ↑ | 0.9320 / 0.8354 / 0.8809 | 0.8933 / 0.8272 / 0.8588 | −0.0387 / −0.0082 / −0.0220 |
| No-Light precision / recall / F1 ↑ | 0.9800 / 0.9951 / 0.9875 | 0.9793 / 0.9930 / 0.9861 | −0.0007 / −0.0021 / −0.0014 |

| seed | 角度MAE: 対照→dilation (°) | 2～5 m RMSE: 対照→dilation (m) | 信号macro F1: 対照→dilation |
| --- | ---: | ---: | ---: |
| 42 | 12.607→13.257 | 0.7370→0.7389 | 0.9039→0.8965 |
| 43 | 14.185→13.855 | 0.7519→0.7406 | 0.9025→0.8797 |
| 44 | 13.810→14.054 | 0.7471→0.7037 | 0.9107→0.8861 |

検証履歴は各seedとも100エポック、各エポックの重みも100個保存されている。対照・新構成の選定重みはハッシュ照合に通過した。[seed別の全指標と差](reports/depth_dilated_decoder_v1/gt_raw/comparison.csv)・[集計JSON](reports/depth_dilated_decoder_v1/gt_raw/comparison.json)・[新構成のテスト結果](reports/depth_dilated_decoder_v1/gt_raw/test_results.csv)。他の3条件は未学習。

### 考察

2～5 mの画素RMSEは平均1.76 cm改善したが、seed 42では悪化し、改善幅はseed 44に大きく依存する。全距離RMSE、2中点角度と短線除外角度は平均で悪化した。信号macro F1は3 seedすべてで悪化し、Greenの再現率は78.57%から74.60%に低下した。深度デコーダーだけの構造変更でも、共有エンコーダーを通じた学習が他タスクへ影響した可能性があるが、因果は今回の結果だけでは確定しない。

したがって、**3タスクを同時に重視する採用候補にはしない**。dilationは重み数と出力解像度を変えず、TFLite・スマートフォン速度は未計測なので、軽量化の達成も主張しない。入口距離の誤差はこのブランチの保存済み集計に含まれないため、2～5 mの画素RMSEを入口距離精度として読み替えない。チャネル数の削減など、速度改善を直接狙う実験とは分けて扱う。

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

**GT/raw training and evaluation completed; the other three conditions remain pending.** All three seeds completed 100 epochs. Validation selected epochs 88/69/61; the matched controls selected 72/69/79. Both were tested on the same 1,074 in-house images. Values below are three-seed means.

| Metric | `main-only` control | Dilation | Difference |
| --- | ---: | ---: | ---: |
| Two-midpoint angle MAE (°) ↓ | 13.534 | 13.722 | +0.188 |
| 2–5 m pixel depth RMSE (m) ↓ | 0.7453 | 0.7277 | −0.0176 |
| All-range pixel depth RMSE (m) ↓ | 2.7648 | 2.7763 | +0.0114 |
| Signal macro F1 ↑ | 0.9057 | 0.8874 | −0.0182 |
| Green recall ↑ | 0.7857 | 0.7460 | −0.0397 |
| Red recall ↑ | 0.8354 | 0.8272 | −0.0082 |

All 100 validation records and epoch weights are present for each seed, and the selected control and candidate checkpoints passed hash verification. See the [paired per-seed results](reports/depth_dilated_decoder_v1/gt_raw/comparison.csv), [aggregate report](reports/depth_dilated_decoder_v1/gt_raw/comparison.json), and [candidate test results](reports/depth_dilated_decoder_v1/gt_raw/test_results.csv). TFLite and phone runtime have not been measured.

### Discussion

Near-depth pixel RMSE improved by 1.76 cm on average, but seed 42 regressed and much of the gain came from seed 44. All-range depth RMSE and midpoint-derived angle MAE worsened on average. Signal macro F1 declined in every seed, including Green recall falling from 78.57% to 74.60%. A change in the depth branch can affect the other tasks through the shared encoder during training, although this experiment does not prove a specific mechanism.

**Do not adopt this candidate as the three-task model.** Dilation did not change parameter shapes or output resolution. No TFLite or phone latency claim is possible yet. The archived metrics do not include crosswalk-entrance distance error; the 2–5 m pixel RMSE must not be presented as entrance-distance accuracy. Test channel reduction separately if the goal is faster inference.
