# 信号識別v3　ImVisibleの混ぜ方の比較 / Signal V3 with ImVisible batch mixing

[日本語](#日本語) | [English](#english)

## 日本語

### 目的

ImVisibleを信号学習に加える際、外部画像を自前画像と同じバッチでエンコーダーに通す変更の効果を測る。信号のクラス別適合率・再現率・F1に加え、角度と2～5 mの深度への影響を確認する。

### 方法

[信号識別v2](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2) の続きとして、同じ外部画像・抽出順・信号損失を使い、順伝播時の混ぜ方だけを比較する。

共通の対照は [補助タスク比較の `main-only`](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)（bbox・高さなし、ImVisibleなし）。混ぜ方の効果は、外部画像ありの次の2方式を同じ教師条件・seedで比較して測る。

| 方式 | エンコーダーへの入力 | BatchNorm |
| --- | --- | --- |
| `separate-frozen-bn` | 自前32枚と外部16枚を別々に処理する信号v2の方式 | 自前画像で更新し、外部画像の処理中は固定 |
| `mixed-batch` | 自前32枚と外部16枚を連結し、一度に処理 | 48枚の統計を共有 |

両方式とも、6エポック目から同じ外部画像を **Red 4・Green 4・No-Light 8** の構成で同じ順に抽出する。外部画像の教師は信号のみで、クラス別重みなしのクロスエントロピーに係数 **0.5** を掛ける。自前画像で深度・信号・4点・物体の有無を学習する。合流方式では深度デコーダーに自前画像の特徴だけを渡す。最初の5エポックは自前画像から深度のみを学習する。

`final` の固定分割、欠損マスク、4点出力、画像拡張なし、効率化変更を含まないEfficientNet-B0と標準デコーダー、FP32、100エポック、seed 42/43/44、検証総合スコアによる重み選定をそろえる。分離方式は信号v2の保存済み結果を条件、データ、ソース、採用重みの照合後に再利用する。対応する保存結果がない条件は分離方式も学習する。

### 結果

**GT/rawの3 seed（42・43・44）を各100エポック実行し、テスト評価まで完了。** 検証で選んだエポックはv2が81・93・84、v3が80・72・76。ほかの3教師条件は未評価。以下は自前final 1,074枚と目視済みImVisible 1,044枚での3 seed平均。角度・深度は自前テストで評価した。

| 構成 / Configuration | 自前・信号macro F1 ↑ | ImVisible・信号macro F1 ↑ | 2点角度MAE (°) ↓ | 2–5 m深度RMSE (m) ↓ | 全深度RMSE (m) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| main-only | 0.9057 | 0.5419 | 13.534 | 0.7453 | 2.7648 |
| v2 分離 | 0.9111 | 0.9008 | 13.611 | 0.7338 | 2.7508 |
| v3 混合 | 0.9151 | 0.9012 | 13.603 | 0.7340 | 2.7716 |

| テスト / Test | クラス / Class | v2 分離 Precision / Recall / F1 | v3 混合 Precision / Recall / F1 |
| --- | --- | --- | --- |
| 自前 final | No-Light | 98.06% / 99.33% / 98.69% | 97.89% / 99.37% / 98.63% |
| 自前 final | Red | 94.08% / 83.13% / 88.23% | 93.95% / 83.13% / 88.20% |
| 自前 final | Green | 89.74% / 83.33% / 86.42% | 93.86% / 82.54% / 87.70% |
| ImVisible | No-Light | 88.19% / 88.25% / 88.22% | 86.42% / 90.87% / 88.59% |
| ImVisible | Red | 88.09% / 88.66% / 88.36% | 89.17% / 85.25% / 87.15% |
| ImVisible | Green | 93.92% / 93.42% / 93.67% | 96.02% / 93.25% / 94.61% |

| テスト / Test | seed | v2 macro F1 | v3 macro F1 | v2→v3 Greenの適合率 |
| --- | ---: | ---: | ---: | ---: |
| 自前 final | 42 | 0.9060 | 0.9149 | 89.74% → 90.24% |
| 自前 final | 43 | 0.9136 | 0.9270 | 87.18% → 97.22% |
| 自前 final | 44 | 0.9138 | 0.9034 | 92.31% → 94.12% |
| ImVisible | 42 | 0.8939 | 0.9020 | 93.40% → 96.23% |
| ImVisible | 43 | 0.9063 | 0.9032 | 93.46% → 95.91% |
| ImVisible | 44 | 0.9023 | 0.8983 | 94.91% → 95.93% |

条件別の `comparison.csv` は共通 `main-only` との差、`vs_separate/comparison.csv` は混合方式と分離方式の差、`signal_comparison.json` は両テストのクラス別指標と混同行列を含む。

### 考察

- 混合方式では、Greenの適合率が自前・ImVisibleともに3 seedすべてで改善した。自前の平均適合率は89.74%から93.86%、再現率は83.33%から82.54%になった。自前のRed→Greenは、3 seed合計で3件から1件に減った。
- 自前のmacro F1は0.9111から0.9151に上がったが、seed 44では低下した。ImVisibleのmacro F1は0.9008から0.9012とほぼ同じで、Redの再現率は88.66%から85.25%に低下。ImVisibleでRedをNo-Lightとした誤分類はseed平均で26.3件から35.0件に増えた。
- 自前の2点角度MAEと2～5 m RMSEは3 seed平均でほぼ同じ。各seedの差は角度で−0.92～＋0.51°、2～5 m RMSEで−4.0～＋5.7 cmだった。全深度RMSEは約2.1 cm増加した。
- 混合順伝播とBatchNorm統計の共有を一つの変更として評価した。GT/rawではGreenを誤って出す頻度を抑える候補になる。全体F1の上昇幅と外部Red再現率の低下を踏まえ、既存の統合モデルで使っている分離方式を維持する。混合方式の統合モデル内での効果は未測定。

### 学習手順

```powershell
.\START_SIGNAL_IMVISIBLE.cmd --verify --profile all --condition all
.\START_SIGNAL_IMVISIBLE.cmd --profile all --condition gt/raw
.\START_SIGNAL_IMVISIBLE.cmd --profile all --condition gt/raw pseudo/raw
.\START_SIGNAL_IMVISIBLE.cmd
```

前回と同じく --profile all または --profile imvisible-red-green-no-light を指定できる。どちらも同じ外部3クラスの構成で分離方式と混合方式を比較する。引数なしは4教師条件すべて。個別に `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` を指定できる。検証時点ではGT/rawとPseudo/rawの分離方式を再利用できるため、全条件で新規18試行となる。共有データと対照の準備は下記の信号v2の手順を参照。中断後は同じコマンドで再開する。結果は主リポジトリの `.local/signal_imvisible_mixing_v1/<条件>/` に保存する。

## English

### Objective

Measure the effect of mixing ImVisible and in-house images into the same encoder batch. Evaluate per-class signal precision, recall, and F1 together with orientation and 2–5 m depth RMSE.

### Method

Use the original bbox-free, height-free, in-house-only `main-only` as the common reference. Compare the existing separate pass with frozen BatchNorm on external images against a single mixed pass whose BatchNorm statistics come from all 48 images. Both use the same 32 in-house images and the same 16 external images per update from epoch 6, sampled as four Red, four Green and eight No-Light. External images supply only signal cross-entropy with coefficient 0.5. Use the same final split, original sensor mask, model, seed, initialization, optimization schedule, validation selection rule, FP32 and 100 epochs per seed. Reuse compatible archived separate-pass runs or train the missing condition.

### Results

GT/raw completed 100 epochs for each of seeds 42/43/44. The selected epochs were 81/93/84 for V2 and 80/72/76 for V3. The other three supervision conditions are awaiting evaluation. The tables above report three-seed means, paired signal scores, and per-class metrics on 1,074 in-house and 1,044 reviewed ImVisible test images. Geometry and depth are reported on the in-house set.

### Discussion

- Green precision improved in all three seeds on both test sets. In-house Green precision rose from 89.74% to 93.86%, with recall moving from 83.33% to 82.54%. In-house Red-to-Green errors fell from three to one when summed across the three seed evaluations.
- In-house macro F1 increased from 0.9111 to 0.9151, with a regression for seed 44. ImVisible macro F1 was essentially unchanged at 0.9008 versus 0.9012. ImVisible Red recall fell from 88.66% to 85.25%.
- In-house point-angle MAE and 2–5 m depth RMSE were essentially unchanged on average, with variation across seeds. Overall depth RMSE increased by about 2.1 cm.
- Joint forwarding and shared BatchNorm statistics form a single treatment. The precision gain makes V3 useful as a signal comparison. The small macro F1 gain and lower external Red recall support keeping the existing separate-pass integration candidate.

### How to train

Run `START_SIGNAL_IMVISIBLE.cmd --profile all --condition gt/raw` for GT/raw or pass other conditions with `--condition`. With no arguments all four run. Add `--verify` to check inputs without training. Rerun the same command to resume. See the Signal V2 instructions below for shared data and control setup.

---

# 信号識別v2　ImVisibleの無点灯を追加 / Signal V2 with No-Light ImVisible images

[日本語](#日本語の学習記録) | [English](#training-summary-in-english)

## 学習手順 / How to train

### 準備 / Prerequisites

PowerShellでこのリポジトリのルートを開きます。CUDAが使えるPCで、Condaの `teacher-training` 環境と [共有データ](DATA_LAYOUT_JA.md) を用意します。起動ファイルはこのリポジトリ内の環境、次に隣の `SparseCompletion_v1` 内の環境を探します。別の場所にある場合は `SPARSECOMPLETION_PYTHON`・`SPARSECOMPLETION_CACHE`、データの場所は `--data-root` で指定できます。

移入元と `main-only` の全4条件の保存結果、および目視済みImVisibleの画像・マニフェストを用意します。旧v1の同条件の結果があればv1との差も出力します。指定可能なプロファイルは `imvisible-red-green-no-light` と `all` です。

Open the repository root in PowerShell on a CUDA-capable machine. Prepare the `teacher-training` Conda environment and the [shared dataset](DATA_LAYOUT_JA.md). The launcher looks for the environment in this repository and then in the sibling `SparseCompletion_v1` directory. Use `SPARSECOMPLETION_PYTHON`, `SPARSECOMPLETION_CACHE`, and `--data-root` for custom locations.

Restore all four imported and `main-only` controls, plus the reviewed ImVisible images and manifest. When the matching V1 results exist, the launcher reports that comparison too. The profile accepts `imvisible-red-green-no-light` or `all`.

### 切り替えと事前確認 / Switch and verify

実行中の学習が終了してから切り替えてください。 `--verify` ではデータと必要な保存済み結果を照合します。

Wait for any running experiment to finish before switching branches. `--verify` checks the data and required saved results without training.

```powershell
git fetch origin
git switch 2026-12-05-signal-imvisible-v2
if ($LASTEXITCODE -eq 0) { .\START_SIGNAL_IMVISIBLE.cmd --verify --condition gt/raw }
```

### 学習開始 / Start training

事前確認が通ったら、次のうち実行したい範囲のコマンドを1行選びます。各試行は100エポック、seed 42・43・44で実行します。

After preflight passes, choose one command below. Each selected configuration runs for 100 epochs with seeds 42, 43, and 44.

```powershell
.\START_SIGNAL_IMVISIBLE.cmd --condition gt/raw # GT/raw の例 / GT/raw example
.\START_SIGNAL_IMVISIBLE.cmd --condition gt/raw pseudo/raw # 複数条件 / Multiple conditions
.\START_SIGNAL_IMVISIBLE.cmd # 外部3クラスの1構成×4条件×3 seed（最大12試行） / one three-class external profile × four conditions × three seeds (up to 12 runs)
```

### 再開と保存先 / Resume and outputs

中断後は同じブランチで同じコマンドを再実行します。保存済みの状態から再開し、同じ設定で完了している条件は再利用します。保存先は `.local/signal_imvisible_v2/`。評価は 条件別の `signal_comparison.json`、保存済みv1がある場合の `vs_v1/`、実験ルートの `comparison.csv` / `comparison.json` で確認できます。

Rerun the same command on the same branch to resume from its saved state. Completed runs with matching settings are reused. Outputs are under `.local/signal_imvisible_v2/`. See per-condition `signal_comparison.json`, `vs_v1/` when matching V1 data exists, and root `comparison.csv` / `comparison.json` for the evaluation.

## 日本語の学習記録

### 目的

v1で低下した外部テストの無点灯識別を、外部バッチに無点灯を含めて回復できるかを調べる。自前テストでの赤・青・無点灯も確認する。

### どんな学習を行ったか

[信号識別v1](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1)の外部バッチを、赤8・青8枚から**赤4・青4・無点灯8枚**に変更した。外部画像は1更新あたり16枚。赤・青は同じseed・エポック・更新でv1が選んだ各8枚の先頭4枚を使う。この比較では無点灯の有無と、赤・青の枚数が同時に変わる。

自前32枚はbbox・高さ・拡張なしの構成を引き継ぎ、深度、信号、横断歩道の有無と4点を学習する。外部画像は6エポック目から信号損失にだけ使い、係数0.5で加える。外部処理中のBatchNorm移動統計は固定した。

**実行済み**はGT/rawとpseudo/rawの各3 seedで6試行。同じseedの外部画像なしとv1を対照にして、自前1,074枚と外部1,044枚を別々に評価した。

共通条件は `final`（訓練3,727枚・検証528枚・テスト1,074枚）、各100エポック、seed 42／43／44、FP32（TF32無効）、自前画像32枚／更新。各seedの重みは検証の角度MAE、2〜5 m深度RMSE、信号macro F1を使う共通スコアで選定した。

### 結果

同じ `final` テストにおけるseed 42・43・44の平均。―は対象の出力や指標がないことを示す。

| 条件 | 構成 | 2中点角度MAE (°) | 2–5 m RMSE (m) | 信号macro F1 |
| --- | --- | --- | --- | --- |
| gt/raw | final-only | 13.534 | 0.745 | 0.9057 |
| gt/raw | imvisible-red-green | 13.995 | 0.718 | 0.8999 |
| gt/raw | imvisible-red-green-no-light | 13.611 | 0.734 | 0.9111 |
| pseudo/raw | final-only | 9.386 | 1.401 | 0.9410 |
| pseudo/raw | imvisible-red-green | 10.087 | 1.405 | 0.9343 |
| pseudo/raw | imvisible-red-green-no-light | 10.295 | 1.398 | 0.9244 |

信号のクラス別指標。Pは適合率、Rは再現率。自前 `final` 1,074枚と外部ImVisible 1,044枚を別に評価した。

| 条件 | テスト | 構成 | 信号macro F1 | 無点灯 P / R / F1 | 赤 P / R / F1 | 青 P / R / F1 |
| --- | --- | --- | --- | --- | --- | --- |
| gt/raw | final | final-only | 0.9057 | 0.9800 / 0.9951 / 0.9875 | 0.9320 / 0.8354 / 0.8809 | 0.9268 / 0.7857 / 0.8487 |
| gt/raw | final | imvisible-red-green | 0.8999 | 0.9779 / 0.9940 / 0.9859 | 0.9359 / 0.8354 / 0.8827 | 0.9145 / 0.7619 / 0.8312 |
| gt/raw | final | imvisible-red-green-no-light | 0.9111 | 0.9806 / 0.9933 / 0.9869 | 0.9408 / 0.8313 / 0.8823 | 0.8974 / 0.8333 / 0.8642 |
| gt/raw | imvisible | final-only | 0.5419 | 0.5416 / 0.8190 / 0.6515 | 0.5237 / 0.6257 / 0.5683 | 0.8973 / 0.2675 / 0.4061 |
| gt/raw | imvisible | imvisible-red-green | 0.5039 | 0.9524 / 0.0302 / 0.0584 | 0.4344 / 0.9795 / 0.6018 | 0.7637 / 0.9632 / 0.8515 |
| gt/raw | imvisible | imvisible-red-green-no-light | 0.9008 | 0.8819 / 0.8825 / 0.8822 | 0.8809 / 0.8866 / 0.8836 | 0.9392 / 0.9342 / 0.9367 |
| pseudo/raw | final | final-only | 0.9410 | 0.9851 / 0.9947 / 0.9899 | 0.9676 / 0.8642 / 0.9129 | 0.9298 / 0.9127 / 0.9201 |
| pseudo/raw | final | imvisible-red-green | 0.9343 | 0.9844 / 0.9954 / 0.9899 | 0.9641 / 0.8724 / 0.9158 | 0.9334 / 0.8651 / 0.8972 |
| pseudo/raw | final | imvisible-red-green-no-light | 0.9244 | 0.9834 / 0.9947 / 0.9890 | 0.9323 / 0.8313 / 0.8782 | 0.9333 / 0.8810 / 0.9061 |
| pseudo/raw | imvisible | final-only | 0.5874 | 0.5400 / 0.8643 / 0.6638 | 0.6554 / 0.6134 / 0.6283 | 0.8843 / 0.3211 / 0.4702 |
| pseudo/raw | imvisible | imvisible-red-green | 0.5713 | 0.9773 / 0.1262 / 0.2157 | 0.4719 / 0.9822 / 0.6375 | 0.7711 / 0.9754 / 0.8607 |
| pseudo/raw | imvisible | imvisible-red-green-no-light | 0.9164 | 0.8997 / 0.8968 / 0.8983 | 0.8955 / 0.9126 / 0.9039 | 0.9514 / 0.9430 / 0.9471 |

### 考察

外部GT/rawのmacro F1はv1の0.5039から0.9008に回復し、No-Light F1も0.0584から0.8822に上がった。自前GT/rawは、外部なしと比べGreen再現率が78.57%→83.33%に上がった一方、適合率は92.68%→89.74%に下がった。pseudo/rawでは外部テストが改善したものの、自前macro F1は外部なしを下回った。外部バッチ全体の改善は確認できるが、赤・青の枚数も変更したため、無点灯追加単独の寄与はこの実験から確定できない。

## Training summary in English

### Purpose

Test whether adding No-Light to the external batch can recover the No-Light performance lost in V1, and measure the effects on all signal classes on the in-house split.

### Training

This branch changed the [V1 signal experiment](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1) batch from eight Red and eight Green to **four Red, four Green, and eight No-Light** images per update. Red and Green are the first four of each class drawn by V1 at the same seed, epoch, and update. The comparison changes both the presence of No-Light supervision and the number of Red and Green samples.

The same 32 in-house images per update train depth, signal state, crosswalk presence, and four corners, with bbox, height, and augmentation disabled. From epoch 6, the 16 external images contribute only the signal loss, weighted by 0.5. BatchNorm running statistics stay fixed in the external pass.

**Completed** six runs in GT/raw and pseudo/raw across three seeds each. We compared seed-matched no-external-data and V1 runs and evaluated in-house (1,074 images) and ImVisible (1,044 images) separately.

All runs use the `final` split (3,727 train, 528 validation, 1,074 test), 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, and 32 in-house images per update. Each seed uses the shared validation score for checkpoint selection, combining angle MAE, 2–5 m depth RMSE, and signal macro F1.

### Results

Mean over seeds 42, 43, and 44 on the same final test split. A dash marks an unavailable output or metric.

| Condition | Profile | Midpoint angle MAE (°) | 2–5 m RMSE (m) | Signal macro F1 |
| --- | --- | --- | --- | --- |
| gt/raw | final-only | 13.534 | 0.745 | 0.9057 |
| gt/raw | imvisible-red-green | 13.995 | 0.718 | 0.8999 |
| gt/raw | imvisible-red-green-no-light | 13.611 | 0.734 | 0.9111 |
| pseudo/raw | final-only | 9.386 | 1.401 | 0.9410 |
| pseudo/raw | imvisible-red-green | 10.087 | 1.405 | 0.9343 |
| pseudo/raw | imvisible-red-green-no-light | 10.295 | 1.398 | 0.9244 |

Per-class signal metrics. P stands for precision and R for recall. The in-house final split (1,074 images) and ImVisible (1,044 images) are scored separately.

| Condition | Test | Profile | Signal macro F1 | No-Light P / R / F1 | Red P / R / F1 | Green P / R / F1 |
| --- | --- | --- | --- | --- | --- | --- |
| gt/raw | final | final-only | 0.9057 | 0.9800 / 0.9951 / 0.9875 | 0.9320 / 0.8354 / 0.8809 | 0.9268 / 0.7857 / 0.8487 |
| gt/raw | final | imvisible-red-green | 0.8999 | 0.9779 / 0.9940 / 0.9859 | 0.9359 / 0.8354 / 0.8827 | 0.9145 / 0.7619 / 0.8312 |
| gt/raw | final | imvisible-red-green-no-light | 0.9111 | 0.9806 / 0.9933 / 0.9869 | 0.9408 / 0.8313 / 0.8823 | 0.8974 / 0.8333 / 0.8642 |
| gt/raw | imvisible | final-only | 0.5419 | 0.5416 / 0.8190 / 0.6515 | 0.5237 / 0.6257 / 0.5683 | 0.8973 / 0.2675 / 0.4061 |
| gt/raw | imvisible | imvisible-red-green | 0.5039 | 0.9524 / 0.0302 / 0.0584 | 0.4344 / 0.9795 / 0.6018 | 0.7637 / 0.9632 / 0.8515 |
| gt/raw | imvisible | imvisible-red-green-no-light | 0.9008 | 0.8819 / 0.8825 / 0.8822 | 0.8809 / 0.8866 / 0.8836 | 0.9392 / 0.9342 / 0.9367 |
| pseudo/raw | final | final-only | 0.9410 | 0.9851 / 0.9947 / 0.9899 | 0.9676 / 0.8642 / 0.9129 | 0.9298 / 0.9127 / 0.9201 |
| pseudo/raw | final | imvisible-red-green | 0.9343 | 0.9844 / 0.9954 / 0.9899 | 0.9641 / 0.8724 / 0.9158 | 0.9334 / 0.8651 / 0.8972 |
| pseudo/raw | final | imvisible-red-green-no-light | 0.9244 | 0.9834 / 0.9947 / 0.9890 | 0.9323 / 0.8313 / 0.8782 | 0.9333 / 0.8810 / 0.9061 |
| pseudo/raw | imvisible | final-only | 0.5874 | 0.5400 / 0.8643 / 0.6638 | 0.6554 / 0.6134 / 0.6283 | 0.8843 / 0.3211 / 0.4702 |
| pseudo/raw | imvisible | imvisible-red-green | 0.5713 | 0.9773 / 0.1262 / 0.2157 | 0.4719 / 0.9822 / 0.6375 | 0.7711 / 0.9754 / 0.8607 |
| pseudo/raw | imvisible | imvisible-red-green-no-light | 0.9164 | 0.8997 / 0.8968 / 0.8983 | 0.8955 / 0.9126 / 0.9039 | 0.9514 / 0.9430 / 0.9471 |

### Interpretation

External GT/raw macro F1 recovered from 0.5039 in V1 to 0.9008, and No-Light F1 rose from 0.0584 to 0.8822. On the in-house GT/raw test, Green recall rose from 78.57% to 83.33% relative to no external data, while precision fell from 92.68% to 89.74%. Pseudo/raw improved externally, but its in-house macro F1 fell relative to no external data. The result reflects the full batch-composition change, including the reduced Red and Green counts.

## 詳細設定と評価記録 / Detailed protocol and evaluation

- [`START_SIGNAL_IMVISIBLE.cmd`](START_SIGNAL_IMVISIBLE.cmd) · [手順と詳細設定 / Detailed protocol and commands](SIGNAL_IMVISIBLE_JA.md)
- [集計 / Summary](reports/final_runs/signal_imvisible_v2/comparison.csv) · [比較 1 / Comparison 1](reports/final_runs/signal_imvisible_v2/gt_raw/vs_v1/comparison.csv) · [比較 2 / Comparison 2](reports/final_runs/signal_imvisible_v2/pseudo_raw/vs_v1/comparison.csv)
- [全実験一覧 / Experiment index](https://github.com/ryosei0905/SparseCompletion_v2/tree/main)

<details>
<summary>旧データでの移入元記録 / Archived upstream experiments on the original split</summary>

## English

### 1. Goal
A lightweight multi-task network (`model.py`, `MultiTaskNet`) for pedestrian assistance from a phone camera (portrait, 512×256), targeting Android (ONNX → TFLite). From one image it predicts:

- **Metric depth** (UNet decoder, 0–20 m)
- **Zebra-crossing bbox + objectness** (up to 4 slots)
- **4 corner keypoints** per crossing
- **Traffic light state**: No-Light / Green / Red
- **Camera height**

### 2. Data (v3)
- 5,000 frames from the Roboflow COCO export (`Zebra Crossing Annotation Ver.2`), each with uint16-mm sensor depth (`depth&imu data baru november 3`). 3,600 crossing objects, 2,011 frames without a crossing. Camera heights are 120–160 cm.
- Image-to-depth sync verified by `frame_id`. **IMU is not used.**
- The split is **by recording session** (seed 42), so test sessions are never seen in training:

  | Split | Frames | Sessions |
  |---|---|---|
  | Train | 3,487 | 180 |
  | Val | 541 | 26 |
  | Test | 972 | 51 |

- Pseudo depth: Depth-Anything-V2-Large (relative), calibrated **per frame** to that frame's GT with a degree-2 polynomial. Mean calibration MAE is 1.28 m.

### 3. Experiment design (2×2 grid)

| | Keypoints `raw` (annotation order) | Keypoints `canonical` (TL, TR, BL, BR) |
|---|---|---|
| **Depth `gt`**: loss on sensor depth, valid pixels only | `gt_raw` | `gt_canonical` |
| **Depth `pseudo`**: loss on Depth-Anything pseudo labels, all pixels | `pseudo_raw` | `pseudo_canonical` |

- **Canonical corner order** (`kpt_order.py`):
  1. Sort the 4 points clockwise around their centroid.
  2. The top edge is the adjacent pair with the smallest mean y; its left end is TL.
  3. Output order is [TL, TR, BL, BR].

  Raw annotations follow a consistent TL/TR/BL/BR order in only ~70% of objects. The common bbox-center quadrant rule fails on 79.9% of objects. The edge-based rule never produces a twisted quad, but ~42% of objects are inherently ambiguous: nearly flat top edge, near-duplicate corners, or corners on the image border.
- Common settings: `efficientnet_b0`, SoftDelta depth loss, L1 + CIoU bbox loss, 50 epochs, batch 32, AdamW + OneCycle (lr 3e-4), single seed 42.
- Evaluation is on the test split. Depth is **always** compared to GT sensor depth (valid pixels, 0.5–20 m).

### 4. Results (test split)

**Depth vs GT sensor**

| Model | δ1 ↑ | AbsRel ↓ | RMSE (m) ↓ | 0–5 m δ1 ↑ | Holes predicted < 2 m ↓ |
|---|---|---|---|---|---|
| gt_raw | **0.770** | 0.215 | 2.79 | **0.846** | 33.5% |
| gt_canonical | **0.770** | 0.211 | 2.78 | 0.843 | 33.8% |
| pseudo_raw | 0.704 | 0.260 | 2.26 | 0.711 | **0.0%** |
| pseudo_canonical | 0.706 | 0.264 | 2.27 | 0.706 | **0.0%** |
| *Teacher (pseudo label itself)* | 0.766 | 0.202 | 2.02 | 0.764 | – |

**Detection, keypoints, traffic light**

| Model | bbox IoU ↑ | kpt err (px) ↓ | PCK@10px ↑ | Light acc | Light bal-acc ↑ | Light macro-F1 ↑ |
|---|---|---|---|---|---|---|
| gt_raw | 0.483 | 41.8 | 0.187 | 0.958 | 0.771 | 0.832 |
| gt_canonical | 0.485 | 40.8 | 0.207 | 0.962 | 0.766 | 0.839 |
| pseudo_raw | 0.564 | 39.3 | 0.263 | **0.968** | **0.818** | **0.880** |
| pseudo_canonical | **0.596** | **35.2** | **0.320** | 0.964 | 0.794 | 0.862 |

Keypoint error is measured after canonicalizing both prediction and GT, so raw and canonical runs are compared fairly. Light test support: No-Light 868, Green 39, Red 65.

Full tables (per zone, per corner, per-class P/R/F1, confusion matrices) are in [`results_v3_en.md`](results_v3_en.md).

### 5. Key findings
1. **Pseudo-trained students copy the teacher, including its errors.** Even with oracle per-frame calibration, the teacher reaches only δ1 0.766. Pseudo students stay below it (~0.705), and their error maps reproduce the teacher's error regions. For example, on the white-car frame the teacher scores δ1 0.62, the pseudo students 0.59–0.67, and the GT students 0.91.
2. **The teacher is weakest at close range (0–5 m).** This is the most important range for pedestrians: GT models reach δ1 0.85 there, pseudo models ~0.71.
3. **GT-trained models fail in sensor holes.** On pixels where the sensor gives no depth (sky, far objects, glossy surfaces), they predict < 2 m on ~34% of pixels. Pseudo models predict 0% there. The two supervision sources have **complementary** weaknesses.
4. **Pseudo depth helps the other heads.** bbox IoU rises from 0.48 to 0.56–0.60, and light balanced accuracy from 0.77 to 0.79–0.82. A plausible reason is denser, smoother depth supervision giving better shared features.
5. **Canonical corner order helps when paired with pseudo depth.** Keypoint error drops from 39.3 to 35.2 px and PCK@10 rises from 0.26 to 0.32, with no keypoint collapse (spread ≈ 1.0). With GT depth the gain is small.
6. **Traffic light:** errors are mostly missed lights predicted as No-Light, not Green↔Red swaps. Red recall (60–66%) is the weakest. Data is limited, and with 39 Green test frames one frame equals 2.6 points.
7. **Detection** works well on near crossings. It misses far or small crossings at the image border and sometimes merges two adjacent crossings into one box.

### 6. Figures

| Depth predictions | Error maps (AbsRel vs GT) |
|---|---|
| ![depth](fig_v3_en_depth.png) | ![error](fig_v3_en_error.png) |

| Detection (GT white dashed, prediction colored) | Traffic light F1 + confusion matrices |
|---|---|
| ![detection](fig_v3_en_detection.png) | ![light](fig_v3_en_light.png) |

### 7. Next steps
- **GT + pseudo (fill-only)**: GT depth on valid pixels, with the teacher filling only the sensor holes (`teacher_fill_only=True` in `train.py`). This targets findings 1–3 together.
- A permutation-invariant ("matched") keypoint loss for ambiguous corners.
- Traffic-light head: class weighting or label smoothing, no hue jitter, and a higher-resolution light branch.
- Multiple seeds to measure variance.

### 8. Reproduce
Environment: conda env `shimo_ml` (Python 3.10, torch 2.5.1, timm 1.0.19, transformers 4.56.1).
```bash
python prepare_v3.py        # extract zips -> ds_v3/, build dataset_v3.csv (session split)
python make_teacher_v3.py   # Depth-Anything-V2-Large pseudo labels + per-frame calibration
python train_v3.py          # train the 2x2 grid, test eval -> eval_results_v3.csv
python evaluate_v3.py       # re-evaluate all checkpoints/v3_*_last.pt
python report_v3_en.py      # English report + figures -> results_v3_en.md, fig_v3_en_*.png
```
The datasets (`ds_v3/`, zip files) and checkpoints are not stored in this repository.

---

## 日本語

### 1. 目的
スマートフォンカメラ画像（縦向き 512×256）から歩行者支援を行う、軽量なマルチタスクネットワーク（`model.py` の `MultiTaskNet`）です。Android への展開（ONNX → TFLite）を想定しています。1枚の画像から以下を推定します。

- **メトリック深度**（UNet デコーダ、0–20 m）
- **横断歩道のバウンディングボックスと objectness**（最大4スロット）
- 横断歩道ごとの **4隅のキーポイント**
- **信号状態**：No-Light / Green / Red
- **カメラ高さ**

### 2. データ（v3）
- Roboflow の COCO エクスポート（`Zebra Crossing Annotation Ver.2`）の 5,000 フレームです。各フレームに uint16（mm）のセンサ深度（`depth&imu data baru november 3`）が付いています。横断歩道オブジェクトは 3,600 個で、横断歩道のないフレームが 2,011 枚あります。カメラ高さは 120–160 cm です。
- 画像と深度の同期は `frame_id` で確認済みです。**IMU は使用していません。**
- 分割は **記録セッション単位**（seed 42）で、テストのセッションは学習に一切含まれません。

  | 分割 | フレーム数 | セッション数 |
  |---|---|---|
  | Train | 3,487 | 180 |
  | Val | 541 | 26 |
  | Test | 972 | 51 |

- 擬似深度：Depth-Anything-V2-Large（相対深度）の出力を、**フレームごとに**そのフレームの GT に2次多項式でキャリブレーションしたものです。キャリブレーションの平均 MAE は 1.28 m です。

### 3. 実験設計（2×2 グリッド）

| | キーポイント `raw`（アノテーション順） | キーポイント `canonical`（TL, TR, BL, BR） |
|---|---|---|
| **深度 `gt`**：センサ深度で学習（有効画素のみ） | `gt_raw` | `gt_canonical` |
| **深度 `pseudo`**：Depth-Anything 擬似ラベルで学習（全画素） | `pseudo_raw` | `pseudo_canonical` |

- **正規化した角の順序**（`kpt_order.py`）：
  1. 4点を重心まわりに時計回りに並べます。
  2. 平均 y が最小の隣接ペアを上辺とし、その左端を TL とします。
  3. 出力順は [TL, TR, BL, BR] です。

  元のアノテーションで TL/TR/BL/BR の順が一貫しているのは約70%だけです。よく使われる「bbox 中心による象限判定」は 79.9% のオブジェクトで失敗します。辺ベースの方法ではねじれた四角形は生じませんが、約42%のオブジェクトは本質的に曖昧です（上辺がほぼ水平、角がほぼ重複、または角が画像端にある）。
- 共通設定：`efficientnet_b0`、SoftDelta 深度損失、L1 + CIoU の bbox 損失、50 エポック、バッチ 32、AdamW + OneCycle（lr 3e-4）、seed 42 の1回のみ。
- 評価はテスト分割で行います。深度は**常に** GT センサ深度と比較します（有効画素、0.5–20 m）。

### 4. 結果（テスト分割）

**深度（GT センサとの比較）**

| モデル | δ1 ↑ | AbsRel ↓ | RMSE (m) ↓ | 0–5 m δ1 ↑ | 欠損部で 2 m 未満と予測 ↓ |
|---|---|---|---|---|---|
| gt_raw | **0.770** | 0.215 | 2.79 | **0.846** | 33.5% |
| gt_canonical | **0.770** | 0.211 | 2.78 | 0.843 | 33.8% |
| pseudo_raw | 0.704 | 0.260 | 2.26 | 0.711 | **0.0%** |
| pseudo_canonical | 0.706 | 0.264 | 2.27 | 0.706 | **0.0%** |
| *教師（擬似ラベルそのもの）* | 0.766 | 0.202 | 2.02 | 0.764 | – |

**検出・キーポイント・信号**

| モデル | bbox IoU ↑ | キーポイント誤差 (px) ↓ | PCK@10px ↑ | 信号 正解率 | 信号 バランス正解率 ↑ | 信号 macro-F1 ↑ |
|---|---|---|---|---|---|---|
| gt_raw | 0.483 | 41.8 | 0.187 | 0.958 | 0.771 | 0.832 |
| gt_canonical | 0.485 | 40.8 | 0.207 | 0.962 | 0.766 | 0.839 |
| pseudo_raw | 0.564 | 39.3 | 0.263 | **0.968** | **0.818** | **0.880** |
| pseudo_canonical | **0.596** | **35.2** | **0.320** | 0.964 | 0.794 | 0.862 |

キーポイント誤差は、予測と GT の両方を正規化順に並べ替えてから測っています。そのため raw と canonical を公平に比較できます。信号のテスト件数は No-Light 868、Green 39、Red 65 です。

全ての表（距離帯別、角ごと、クラス別 P/R/F1、混同行列）は [`results_v3_en.md`](results_v3_en.md) にあります。

### 5. 主な知見
1. **擬似ラベルで学習したモデルは、誤りも含めて教師をそのまま模倣します。** フレームごとの理想的なキャリブレーションを使っても、教師の δ1 は 0.766 にとどまります。擬似ラベルで学習したモデルはそれを下回り（約 0.705）、誤差マップも教師と同じ領域で誤っています。たとえば白い車のフレームでは、教師が δ1 0.62、pseudo モデルが 0.59–0.67、GT モデルが 0.91 です。
2. **教師は近距離（0–5 m）が最も弱いです。** 歩行者にとって最も重要な範囲で、GT モデルは δ1 0.85、pseudo モデルは約 0.71 です。
3. **GT で学習したモデルはセンサの欠損部で破綻します。** センサが深度を返さない画素（空、遠方物体、光沢面）の約34%で 2 m 未満と予測します。pseudo モデルではこれが 0% です。2つの教師信号は**相補的な**弱点を持っています。
4. **擬似深度は他のヘッドの性能を向上させます。** bbox IoU は 0.48 から 0.56–0.60 に、信号のバランス正解率は 0.77 から 0.79–0.82 に上がります。密で滑らかな深度教師信号によって、共有特徴が良くなったためと考えられます。
5. **正規化した角の順序は、擬似深度と組み合わせたときに有効です。** キーポイント誤差は 39.3 から 35.2 px に下がり、PCK@10 は 0.26 から 0.32 に上がります。キーポイントの崩壊もありません（spread ≈ 1.0）。GT 深度との組み合わせでは改善は小さいです。
6. **信号：** 誤りの多くは信号の見逃し（No-Light と予測）で、Green と Red の取り違えではありません。Red の再現率（60–66%）が最も低いです。データ量が少なく、テストの Green は 39 枚しかないため、1枚で 2.6 ポイント変わります。
7. **検出**は近くの横断歩道ではうまく機能します。画像端にある遠方や小さな横断歩道は見逃しやすく、隣接する2つの横断歩道を1つの箱にまとめてしまうこともあります。

### 6. 図

| 深度予測 | 誤差マップ（GT に対する AbsRel） |
|---|---|
| ![depth](fig_v3_en_depth.png) | ![error](fig_v3_en_error.png) |

| 検出（GT：白破線、予測：色付き） | 信号の F1 と混同行列 |
|---|---|
| ![detection](fig_v3_en_detection.png) | ![light](fig_v3_en_light.png) |

### 7. 今後の課題
- **GT + 擬似ラベル（欠損補完のみ）**：有効画素では GT 深度を使い、教師はセンサ欠損部だけを補完します（`train.py` の `teacher_fill_only=True`）。知見 1–3 にまとめて対処できます。
- 曖昧な角に対応する、並べ替え不変（matched）のキーポイント損失。
- 信号ヘッドの改善：クラス重み付けや label smoothing、色相ジッタの除去、高解像度の信号ブランチ。
- 複数シードによる分散の評価。

### 8. 再現手順
環境：conda env `shimo_ml`（Python 3.10、torch 2.5.1、timm 1.0.19、transformers 4.56.1）。
```bash
python prepare_v3.py        # zip を ds_v3/ に展開し、dataset_v3.csv を作成（セッション単位で分割）
python make_teacher_v3.py   # Depth-Anything-V2-Large 擬似ラベル + フレームごとのキャリブレーション
python train_v3.py          # 2x2 グリッドを学習し、テスト評価 -> eval_results_v3.csv
python evaluate_v3.py       # checkpoints/v3_*_last.pt を全て再評価
python report_v3_en.py      # 英語レポートと図 -> results_v3_en.md, fig_v3_en_*.png
```
データセット（`ds_v3/` と zip ファイル）とチェックポイントはこのリポジトリには含めていません。

</details>

## TFLite変換 / TFLite export

FP32・FP16の変換手順は [TFLite変換](TFLITE_EXPORT.md) を参照してください。
See [TFLite export](TFLITE_EXPORT.md) for FP32 and FP16 conversion.
