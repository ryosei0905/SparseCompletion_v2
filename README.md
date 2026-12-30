# 統合候補 E：色処理の追加 / Integrated candidate E

## 目的 / Objective

統合候補Dに色処理を一つだけ加え、明所で色が薄く見える信号の誤 Green を減らせるか検証する。色処理の単独実験は未完了のため、優良手法を先に決めず、候補ごとに独立した実験IDで学習・比較する。

Add one color method at a time to candidate D. The six isolated color experiments are not yet evaluated, so this branch does not assume a winner. Each profile has a separate identity and result path.

## 方法 / Method

入力は従来の 256×512 RGB、3チャネルを保つ。固定処理は saturation・clahe・color-difference・gamma で、訓練・検証・テストおよび ImVisible の信号画像に同じ変換を適用する。確率的処理は exposure-saturation・white-balance で、訓練画像だけに seed・epoch・画像番号に基づいて適用する。深度の欠損マスク、正解値、分割は変更しない。Dの ImVisible 混合と難例学習は維持する。

Keep 256×512 three-channel RGB. Fixed profiles (saturation, clahe, color-difference, gamma) transform train, validation, test and external signal images consistently. Random profiles (exposure-saturation, white-balance) affect training images only, deterministically by seed, epoch and index. Depth masks, labels and splits remain unchanged. D's ImVisible mixture and hard-negative loss remain active.

FP32、batch 32、100 epoch、seed 42/43/44、GT/pseudo × raw/canonical、検証総合スコアでの重み選定を使用する。結果をDと比較し、testを使って色処理パラメータを調整しない。

Use FP32, batch 32, 100 epochs, seeds 42/43/44, selectable supervision conditions and validation-only checkpoint selection. Compare with D without tuning on test.

## 実行方法 / Run

```powershell
.\START_INTEGRATED_SIGNAL_E.cmd --verify --condition gt/raw --color-profile saturation
.\START_INTEGRATED_SIGNAL_E.cmd --condition gt/raw --color-profile saturation
.\START_INTEGRATED_SIGNAL_E.cmd --condition pseudo/raw --color-profile exposure-saturation
```

`--color-profile` は必須。6候補を一度に実行せず、個別実験として選ぶ。出力は `.local/integrated_color_processing_v1/<condition>/<config-id>/`。学習は手動開始。

`--color-profile` is required. Select each profile separately. Outputs use distinct configuration IDs. Training starts manually.

## 結果 / Results

GT/rawのみ。固定train/val/testは3727/528/1074枚、FP32、batch 32、100 epoch×seed 42/43/44、epoch 6〜100の検証スコアで重みを選択。ImVisible目視確認済み訓練3653枚のみ（8/4/4）、信号損失0.5、Red/No-Light上位25%の追加CE 0.5。外部test 1044は別評価。

GT/raw only; frozen final train/val/test 3727/528/1074, FP32, batch 32, 100 epochs × seeds 42/43/44, epoch 6–100 validation-only selection with same epoch-100 reference. Reviewed ImVisible train-only 3653 images, 8/4/4 per update, signal weight 0.5 and top 25% in-house No-Light/Red hard-negative extra CE 0.5. External test 1044, separate.

Config: `5d58800d3b0d5c919c22`; selected epochs: 82, 72, 65. 300 epoch and selected weight hashes verified, fixed test & external test complete; all six TFLite files verified. Training/evaluation exit 0.

| Validation-selected color | Macro F1 | Green recall | Angle MAE ° | Depth RMSE m | Red→G | No-Light→G |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.9067 | 0.7460 | 14.7161 | 0.7900 | 3 | 0 |
| signal-saturation-v1 | 0.8946 | 0.7460 | 14.9676 | 0.7817 | 5 | 0 |
| signal-clahe-v1 | 0.9127 | 0.7619 | 14.4323 | 0.7784 | 2 | 0 |
| signal-color-difference-v1 | 0.9025 | 0.7460 | 14.8215 | 0.7895 | 5 | 0 |
| signal-gamma-v1 | 0.8649 | 0.6508 | 14.5232 | 0.7629 | 6 | 1 |
| signal-exposure-saturation-augmentation-v1 | 0.8851 | 0.7143 | 15.4128 | 0.7416 | 3 | 4 |
| signal-white-balance-augmentation-v1 | 0.8911 | 0.7460 | 13.9627 | 0.7924 | 6 | 0 |

#### 固定test / Fixed test (3-seed means)

| Metric | main-only | rank1 corrected-mask | lightweight-only | D | Candidate |
|---|---:|---:|---:|---:|---:|
| Macro F1 | 0.9057 | 0.9352 | 0.9342 | 0.9241 | 0.9206 |
| 2-point angle MAE (deg) | 13.5340 | 8.1098 | 8.2952 | 8.7713 | 8.9072 |
| 2–5 m RMSE (m) | 0.7453 | 0.7331 | 0.6900 | 0.6848 | 0.7117 |
| No-Light precision | 0.9800 | 0.9854 | 0.9864 | 0.9831 | 0.9827 |
| No-Light recall | 0.9951 | 0.9958 | 0.9944 | 0.9958 | 0.9958 |
| No-Light f1 | 0.9875 | 0.9906 | 0.9904 | 0.9894 | 0.9892 |
| Green precision | 0.9268 | 0.9250 | 0.9416 | 0.9531 | 0.9541 |
| Green recall | 0.7857 | 0.8651 | 0.8730 | 0.8016 | 0.8175 |
| Green f1 | 0.8487 | 0.8926 | 0.9053 | 0.8705 | 0.8801 |
| Red precision | 0.9320 | 0.9685 | 0.9363 | 0.9472 | 0.9333 |
| Red recall | 0.8354 | 0.8807 | 0.8807 | 0.8807 | 0.8560 |
| Red f1 | 0.8809 | 0.9224 | 0.9070 | 0.9123 | 0.8925 |
| Red→Green (sum) | 3 | 3 | 2 | 2 | 2 |
| No-Light→Green (sum) | 5 | 6 | 5 | 3 | 3 |

#### 主対照seed別 / Paired primary-control seeds

| Metric (D → candidate) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9273 → 0.9336 | 0.9316 → 0.9180 | 0.9133 → 0.9102 | 0.9241 → 0.9206 |
| 2-point angle MAE (deg) | 7.8429 → 8.2729 | 9.2956 → 8.5715 | 9.1753 → 9.8772 | 8.7713 → 8.9072 |
| 2–5 m RMSE (m) | 0.7280 → 0.7452 | 0.6394 → 0.7037 | 0.6869 → 0.6862 | 0.6848 → 0.7117 |
| No-Light precision | 0.9834 → 0.9854 | 0.9864 → 0.9844 | 0.9793 → 0.9784 | 0.9831 → 0.9827 |
| No-Light recall | 0.9958 → 0.9958 | 0.9947 → 0.9937 | 0.9968 → 0.9979 | 0.9958 → 0.9958 |
| No-Light f1 | 0.9896 → 0.9906 | 0.9906 → 0.9890 | 0.9880 → 0.9880 | 0.9894 → 0.9892 |
| Green precision | 0.9706 → 0.9474 | 0.9459 → 0.9444 | 0.9429 → 0.9706 | 0.9531 → 0.9541 |
| Green recall | 0.7857 → 0.8571 | 0.8333 → 0.8095 | 0.7857 → 0.7857 | 0.8016 → 0.8175 |
| Green f1 | 0.8684 → 0.9000 | 0.8861 → 0.8718 | 0.8571 → 0.8684 | 0.8705 → 0.8801 |
| Red precision | 0.9481 → 0.9467 | 0.9359 → 0.9103 | 0.9577 → 0.9429 | 0.9472 → 0.9333 |
| Red recall | 0.9012 → 0.8765 | 0.9012 → 0.8765 | 0.8395 → 0.8148 | 0.8807 → 0.8560 |
| Red f1 | 0.9241 → 0.9103 | 0.9182 → 0.8931 | 0.8947 → 0.8742 | 0.9123 → 0.8925 |
| Red→Green | 0 → 1 | 1 → 1 | 1 → 0 | 0.666667 → 0.666667 |
| No-Light→Green | 1 → 1 | 1 → 1 | 1 → 1 | 1 → 1 |

#### 外部固定test / ImVisible external test

| Metric | rank1 corrected-mask | lightweight-only | D | Candidate |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9247 | 0.9200 | 0.9213 | 0.9076 |
| No-Light precision | 0.9022 | 0.8967 | 0.8913 | 0.8692 |
| No-Light recall | 0.9214 | 0.9095 | 0.9238 | 0.9190 |
| No-Light f1 | 0.9116 | 0.9030 | 0.9072 | 0.8932 |
| Green precision | 0.9512 | 0.9475 | 0.9506 | 0.9546 |
| Green recall | 0.9509 | 0.9491 | 0.9456 | 0.9395 |
| Green f1 | 0.9509 | 0.9483 | 0.9481 | 0.9470 |
| Red precision | 0.9291 | 0.9215 | 0.9350 | 0.9191 |
| Red recall | 0.8948 | 0.8962 | 0.8839 | 0.8497 |
| Red f1 | 0.9116 | 0.9086 | 0.9087 | 0.8825 |
| Red→Green (sum) | 7 | 2 | 5 | 4 |
| No-Light→Green (sum) | 49 | 58 | 51 | 47 |

| Metric (D → candidate) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9168 → 0.9090 | 0.9238 → 0.9153 | 0.9235 → 0.8984 | 0.9213 → 0.9076 |
| No-Light precision | 0.8871 → 0.8759 | 0.8943 → 0.8853 | 0.8924 → 0.8463 | 0.8913 → 0.8692 |
| No-Light recall | 0.9167 → 0.9071 | 0.9262 → 0.9190 | 0.9286 → 0.9310 | 0.9238 → 0.9190 |
| No-Light f1 | 0.9016 → 0.8912 | 0.9099 → 0.9019 | 0.9102 → 0.8866 | 0.9072 → 0.8932 |
| Green precision | 0.9500 → 0.9467 | 0.9545 → 0.9573 | 0.9474 → 0.9597 | 0.9506 → 0.9546 |
| Green recall | 0.9500 → 0.9342 | 0.9395 → 0.9447 | 0.9474 → 0.9395 | 0.9456 → 0.9395 |
| Green f1 | 0.9500 → 0.9404 | 0.9469 → 0.9510 | 0.9474 → 0.9495 | 0.9481 → 0.9470 |
| Red precision | 0.9261 → 0.9145 | 0.9319 → 0.9142 | 0.9471 → 0.9286 | 0.9350 → 0.9191 |
| Red recall | 0.8730 → 0.8770 | 0.8975 → 0.8730 | 0.8811 → 0.7992 | 0.8839 → 0.8497 |
| Red f1 | 0.8987 → 0.8954 | 0.9144 → 0.8931 | 0.9130 → 0.8590 | 0.9087 → 0.8825 |
| Red→Green | 1 → 1 | 2 → 2 | 2 → 1 | 1.66667 → 1.33333 |
| No-Light→Green | 18 → 19 | 15 → 14 | 18 → 14 | 17 → 15.6667 |

#### TFLite fixed test

| Metric | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| Macro F1 | 0.9206 | 0.9206 | 0.9206 |
| 2-point angle MAE (deg) | 8.9072 | 8.9072 | 8.9074 |
| 2–5 m RMSE (m) | 0.7117 | 0.7117 | 0.7116 |
| No-Light precision | 0.9827 | 0.9827 | 0.9827 |
| No-Light recall | 0.9958 | 0.9958 | 0.9958 |
| No-Light f1 | 0.9892 | 0.9892 | 0.9892 |
| Green precision | 0.9541 | 0.9541 | 0.9541 |
| Green recall | 0.8175 | 0.8175 | 0.8175 |
| Green f1 | 0.8801 | 0.8801 | 0.8801 |
| Red precision | 0.9333 | 0.9333 | 0.9333 |
| Red recall | 0.8560 | 0.8560 | 0.8560 |
| Red f1 | 0.8925 | 0.8925 | 0.8925 |
| Red→Green (sum) | 2 | 2 | 2 |
| No-Light→Green (sum) | 3 | 3 | 3 |
| Max image depth p99 error (m) | — | 0.000065 | 0.094884 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean file size MB (decimal) | — | 15.778 | 7.946 |

#### TFLite external test

| Metric | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| Macro F1 | 0.9076 | 0.9076 | 0.9076 |
| No-Light precision | 0.8692 | 0.8692 | 0.8692 |
| No-Light recall | 0.9190 | 0.9190 | 0.9190 |
| No-Light f1 | 0.8932 | 0.8932 | 0.8932 |
| Green precision | 0.9546 | 0.9546 | 0.9546 |
| Green recall | 0.9395 | 0.9395 | 0.9395 |
| Green f1 | 0.9470 | 0.9470 | 0.9470 |
| Red precision | 0.9191 | 0.9191 | 0.9191 |
| Red recall | 0.8497 | 0.8497 | 0.8497 |
| Red f1 | 0.8825 | 0.8825 | 0.8825 |
| Red→Green (sum) | 4 | 4 | 4 |
| No-Light→Green (sum) | 47 | 47 | 47 |

## 考察 / Discussion

Eの学習前に、固定testではなく検証で選択された重みの結果だけを用いた（Green 21枚/seed）。CLAHEのみがmain-onlyに対し誤Green 3→2、F1 0.9067→0.9127、Green recall・角度・深度を改善。単独CLAHEの固定testでは誤Green 8→13、F1 0.9057→0.8830と悪化した。E対Dで追加効果を検証する。EはCLAHEだけを実行、他5候補は未実行。TFLiteにはリサイズ後RGB→Lab LチャネルCLAHE（clip 2.0、8×8格子）→正規化1回が必要で、処理はモデル外。Webの露出補正とは別物。

主対照（D）との差：Macro F1 0.9241 → 0.9206, angle MAE 8.771 → 8.907°, depth RMSE 0.6848 → 0.7117 m, Green precision 0.9531 → 0.9541, recall 0.8016 → 0.8175, Red→Green 2 → 2, No-Light→Green 3 → 3. 誤Green総数は5 → 5。ImVisible fixed test: macro F1 0.9213 → 0.9076, Green recall 0.9456 → 0.9395, false Green 56 → 51. main-onlyとの差は参考であり、構成・深度マスクが異なるため単独要因の効果とはいえない：Macro F1 0.9057 → 0.9206, angle MAE 13.534 → 8.907°, depth RMSE 0.7453 → 0.7117 m, Green precision 0.9268 → 0.9541, recall 0.7857 → 0.8175, Red→Green 3 → 2, No-Light→Green 5 → 3.。誤認識件数は同一画像の3 seed分の予測を合算した値で、独立した危険事象の数ではない。Greenのサンプル数が少なく、固定testの探索的比較は実環境での横断安全性を保証しない。TFLiteはPCのCPU評価であり、スマートフォンの速度・実歩行距離精度は未測定。

Selection before E training: selected validation checkpoints only, Green support 21/seed. CLAHE was the unique candidate improving false Green (3→2), F1 (.9067→.9127), Green recall, angle and depth relative to main-only. Standalone fixed test worsened false Green 8→13 and macro F1 .9057→.8830; not a test win. E vs D is the incremental comparison. Only CLAHE was run; the five other E profiles were not run. TFLite input requires post-resize RGB→Lab L CLAHE (clip 2.0, grid 8×8)→normalize once, outside the graph. App Web-only exposure is not CLAHE.

Primary comparison (D): Macro F1 0.9241 → 0.9206, angle MAE 8.771 → 8.907°, depth RMSE 0.6848 → 0.7117 m, Green precision 0.9531 → 0.9541, recall 0.8016 → 0.8175, Red→Green 2 → 2, No-Light→Green 3 → 3. Macro F1 worsened; angle worsened; depth worsened; false-Green total 5 → 5. ImVisible fixed test: macro F1 0.9213 → 0.9076, Green recall 0.9456 → 0.9395, false Green 56 → 51. Main-only comparison is contextual, not an isolated hard-negative or color effect: Macro F1 0.9057 → 0.9206, angle MAE 13.534 → 8.907°, depth RMSE 0.7453 → 0.7117 m, Green precision 0.9268 → 0.9541, recall 0.7857 → 0.8175, Red→Green 3 → 2, No-Light→Green 5 → 3. Counts sum repeated seed-frame predictions, not unique hazardous events. Small Green support and the held-out exploratory comparison do not establish real-world crossing safety. TFLite evaluation used desktop CPU; phone latency and actual walking-distance accuracy are unmeasured.

---

[親ブランチの記録 / Parent branch record](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-29-integrated-signal-mix-hard-negative-v1)
