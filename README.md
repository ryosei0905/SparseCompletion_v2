# 元画像と左右反転画像を併用する学習 / Paired horizontal-flip augmentation

## 目的 / Purpose

`main-only` を対照に、各訓練画像の元の向きと左右反転を両方学習する効果を測る。明るさ・コントラスト調整を毎回適用する3条件を使い、反転の抽選方法と更新回数の影響を確認する。

Use the original main-only experiment as the control. Compare Bernoulli flipping, pairs at the same update budget, and full pairs for every source image.

## 方法 / Method

対照は、補助タスク検証で学習済みの同一教師条件の `main-only`。EfficientNet-B0、従来の深度デコーダー、bbox・高さの補助損失なし。深度欠損マスクの処理、学習損失、検証での重み選定と既存の評価手順も対照に合わせる。横断歩道角度は予測した4点から2中点を算出して評価する。 [保存済みの対照](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1#結果)

| `--profile` | 学習時に使う向き / Training views | 学習の更新回数 / Updates per epoch |
| --- | --- | ---: |
| main-only（保存済み対照 / archived control） | 元画像 / Original images | 116 |
| `random-flip` | 画像ごとに50%で左右反転 / Independent 50% horizontal flip | 116 |
| `paired-matched-updates` | 抽選した1,856枚から元・反転を各1件、計3,712入力 / Both views of 1,856 sampled sources | 116 |
| `paired-full` | 訓練3,727枚の元・反転を各1件、計7,454入力 / Both views of all 3,727 sources | 233 |

訓練用の元ファイルを参照し、反転と明るさ・コントラスト調整を読み込み時に適用する。明るさは0.85〜1.15倍、コントラストは0.90〜1.10倍で、元・反転それぞれに別の倍率を引く。反転時はセンサ深度、マスク、擬似深度、4点を画像と揃える。自前の訓練3,727枚、検証528枚、テスト1,074枚。各100エポック、seed 42・43・44、FP32、通常バッチ32。`paired-full` は最後の30入力も使う。

All arms retain the original main-only architecture, depth-mask policy, losses, dataset splits, validation-based checkpoint selection and test metrics. The three augmentation profiles apply the same brightness and contrast ranges on load. Validation and testing use the original images. Schedule 100 epochs, FP32 and batch size 32, with a final 30-image batch in the full-pair arm.

## 結果 / Results

拡張ありの本学習は開始待ち。以下は対応する拡張なしの `main-only` の自前テスト、3 seed平均。

The augmentation runs are pending. The table gives the verified, archived main-only PyTorch control means over three seeds.

| 教師条件 / Condition | 2点角度MAE (°) ↓ | 2–5 m RMSE (m) ↓ | 信号macro F1 ↑ |
| --- | ---: | ---: | ---: |
| gt/raw | 13.534 | 0.7453 | 0.9057 |
| gt/canonical | 15.927 | 0.7365 | 0.8840 |
| pseudo/raw | 9.386 | 1.4012 | 0.9410 |
| pseudo/canonical | 11.416 | 1.4074 | 0.9350 |

## 考察 / Interpretation

`random-flip` と `paired-matched-updates` は同じ更新回数で比べる。後者は同じ元画像に対して両方向を学習する分、各エポックで参照する元画像の数が変わる。`paired-full` は元・反転を各エポックですべて使うため、結果には入力数と更新回数の増加も含まれる。2点角度MAE、近距離RMSE、信号クラス別の適合率・再現率・F1を同じテスト分割で確認する。

The equal-update comparison measures the effect of pairing views at a fixed budget, with lower per-epoch source diversity in the paired arm. The full-pair result includes the effect of additional updates. Report two-point angle MAE, near-depth RMSE and per-class signal metrics on the fixed test set.

## 実行 / Usage

引数なしはGT/rawの `paired-full` を3 seedで学習し、保存済み `main-only` を比較表に載せる。更新回数をそろえた追加比較を行う場合は `--profile random-flip paired-matched-updates` を選ぶ。`--profile all` は拡張3条件を選ぶ。`--verify` は保存済み対照と件数を確認する。中断したら同じコマンドで再開する。

The default trains the GT/raw full-pair profile and reports it alongside the archived main-only control. Select both random flipping and matched-update pairs for the additional equal-update comparison. Use `--profile all` to train all three augmentation profiles. Re-run the same command to resume.

```powershell
.\START_AUGMENTATION.cmd --verify
.\START_AUGMENTATION.cmd
.\START_AUGMENTATION.cmd --profile paired-full --condition gt/raw
.\START_AUGMENTATION.cmd --profile random-flip paired-matched-updates --condition gt/raw
.\START_AUGMENTATION.cmd --verify --condition all
```

選択肢 / Conditions — `gt/raw`, `gt/canonical`, `pseudo/raw`, `pseudo/canonical`.
比較結果 / Results — `.local/augmentation_v2/comparison.csv` と `comparison.json`.
