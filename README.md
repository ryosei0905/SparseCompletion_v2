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

GT/rawの `paired-full` はseed 42・43・44すべてが100エポック、各23,300更新まで完了し、検証で選んだ重みを照合済み。自前テスト1,074枚のPyTorch評価を同一seedの `main-only` と比較した。

All three GT/raw `paired-full` runs completed 100 epochs and 23,300 updates per seed. Selected checkpoint hashes were verified. Test results are PyTorch means over three matched seeds on 1,074 in-house images.

| 指標 / Metric | main-only | paired-full |
| --- | ---: | ---: |
| 2点角度MAE (°) ↓ | 13.534 | 15.919 |
| 短い中心線を除いた角度MAE / Angle MAE for lines ≥32 px (°) ↓ | 11.885 | 14.626 |
| 全距離RMSE / Overall depth RMSE (m) ↓ | 2.7648 | 2.9342 |
| 2–5 m RMSE (m) ↓ | 0.7453 | 0.7736 |
| 全距離δ₁ / Overall δ₁ ↑ | 79.59% | 77.57% |
| 2–5 m δ₁ ↑ | 87.22% | 86.85% |
| 信号macro F1 / Signal macro F1 ↑ | 0.9057 | 0.8972 |
| 信号正解率 / Signal accuracy ↑ | 97.49% | 97.27% |
| 横断歩道の有無F1 / Objectness F1 ↑ | 0.9076 | 0.9116 |

| 信号 / Signal class | main-only precision / recall / F1 | paired-full precision / recall / F1 |
| --- | ---: | ---: |
| No-Light | 98.00% / 99.51% / 98.75% | 97.73% / 99.61% / 98.66% |
| Red | 93.20% / 83.54% / 88.09% | 93.30% / 79.84% / 86.02% |
| Green | 92.68% / 78.57% / 84.87% | 92.50% / 77.78% / 84.48% |

| Seed | 選定エポック / Selected epoch (main-only → paired-full) | Δ 2点角度MAE (°) | Δ 2–5 m RMSE (m) | Δ 信号macro F1 |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 72 → 52 | +2.106 | −0.0039 | +0.0002 |
| 43 | 69 → 55 | +3.943 | +0.0249 | −0.0034 |
| 44 | 79 → 65 | +1.105 | +0.0639 | −0.0222 |

差分は `paired-full − main-only`。1 seed当たりの学習ログ上の時間は対照が平均約57分、拡張ありが平均約102分。その他のプロファイル・教師条件は実行待ち。

Deltas are paired-full minus main-only. Logged training time averaged 57 minutes per seed for main-only and 102 minutes for paired-full. The other augmentation profiles and supervision conditions await training.

## 考察 / Interpretation

`paired-full` では角度MAEが3 seedすべてで悪化し、32 px未満を除いても平均2.741°悪化した。全距離RMSEは3 seedすべてで悪化し、2〜5 m RMSEは平均2.83 cm増加した。信号はRedの再現率低下が最も大きく、3.70ポイント下がった。今回のGT/rawでは、3タスクを重視した候補として `main-only` を支持する。

角度・深度・信号の差には、両方向の使用、明るさ・コントラスト調整、更新回数の増加が含まれる。要因を検証する場合は、`random-flip` と `paired-matched-updates` の更新回数をそろえた比較を使える。

Point-angle MAE and overall depth RMSE increased for all three seeds. Near-range RMSE rose by 2.83 cm on average, and Red recall fell by 3.70 percentage points. The three primary GT/raw tasks favor main-only in this comparison. The experiment combines pairing, photometric augmentation and additional updates. The optional equal-update profiles can compare the two ways of presenting mirrored samples at the same update budget.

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
