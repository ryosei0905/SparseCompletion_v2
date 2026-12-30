# 統合候補 D：外部信号画像と難例学習 / Integrated candidate D

## 目的 / Objective

軽量深度デコーダーを用いる統合モデルに信号画像と難例学習を加え、No-Light・Red を Green とする誤りを減らしつつ、角度と深度を維持できるか調べる。

Test whether external signal-only images and in-house hard negatives reduce unsafe false Green in the integrated lightweight-decoder model without harming angle or depth.

## 方法 / Method

統合 V3 の共通順位1（EfficientNet-B0、bbox補助あり・高さなし、拡張なし、4点＋直接角度、2～5 m 深度重み2倍、同時学習）を基に、既存の4段軽量深度デコーダーを使う。自前32枚/更新に ImVisible の目視済み No-Light 8・Red 4・Green 4枚を加え、外部画像には重み0.5の信号損失だけを適用する。自前 Red・No-Light それぞれのうち Green と誤認しやすい上位25%に重み0.5の追加交差エントロピーをかける。

The base is Integrated V3 rank one with its lightweight depth decoder. Add 8/4/4 reviewed ImVisible No-Light/Red/Green images to each update for signal-only loss (weight 0.5). Add cross entropy (weight 0.5) to the top 25% most Green-prone in-house Red and No-Light samples within each class.

固定 final 分割、FP32、batch 32、100 epoch、seed 42/43/44、既存の検証総合スコアで重みを選ぶ条件は維持する。GT/pseudo × raw/canonical を指定できる。対照は既存の統合 V3 共通順位1と軽量デコーダー単独結果。

Keep the final split, FP32, batch 32, 100 epochs, seeds 42/43/44 and validation-score selection. Four supervision conditions are selectable. Controls are the saved Integrated V3 rank-one and lightweight-decoder-only runs.

## 実行方法 / Run

```powershell
.\START_INTEGRATED_SIGNAL_D.cmd --verify --condition gt/raw
.\START_INTEGRATED_SIGNAL_D.cmd --condition gt/raw
.\START_INTEGRATED_SIGNAL_D.cmd --condition gt/canonical pseudo/raw pseudo/canonical
```

引数なしは GT/raw。学習は手動開始。出力先は `.local/integrated_signal_mix_hard_negative_v1/<condition>/<config-id>/`。

No arguments select GT/raw. Training is manually started. Results are stored at the path above.

## 結果 / Results

GT/rawのみ。固定train/val/testは3727/528/1074枚、FP32、batch 32、100 epoch×seed 42/43/44、epoch 6〜100の検証スコアで重みを選択。ImVisible目視確認済み訓練3653枚のみ（8/4/4）、信号損失0.5、Red/No-Light上位25%の追加CE 0.5。外部test 1044は別評価。

GT/raw only; frozen final train/val/test 3727/528/1074, FP32, batch 32, 100 epochs × seeds 42/43/44, epoch 6–100 validation-only selection with same epoch-100 reference. Reviewed ImVisible train-only 3653 images, 8/4/4 per update, signal weight 0.5 and top 25% in-house No-Light/Red hard-negative extra CE 0.5. External test 1044, separate.

Config: `3b08b4365201c3ad572f`; selected epochs: 80, 65, 67. 300 epoch and selected weight hashes verified, fixed test & external test complete; all six TFLite files verified. Training/evaluation exit 0.

#### 固定test / Fixed test (3-seed means)

| Metric | main-only | rank1 corrected-mask | lightweight-only | Candidate |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9057 | 0.9352 | 0.9342 | 0.9241 |
| 2-point angle MAE (deg) | 13.5340 | 8.1098 | 8.2952 | 8.7713 |
| 2–5 m RMSE (m) | 0.7453 | 0.7331 | 0.6900 | 0.6848 |
| No-Light precision | 0.9800 | 0.9854 | 0.9864 | 0.9831 |
| No-Light recall | 0.9951 | 0.9958 | 0.9944 | 0.9958 |
| No-Light f1 | 0.9875 | 0.9906 | 0.9904 | 0.9894 |
| Green precision | 0.9268 | 0.9250 | 0.9416 | 0.9531 |
| Green recall | 0.7857 | 0.8651 | 0.8730 | 0.8016 |
| Green f1 | 0.8487 | 0.8926 | 0.9053 | 0.8705 |
| Red precision | 0.9320 | 0.9685 | 0.9363 | 0.9472 |
| Red recall | 0.8354 | 0.8807 | 0.8807 | 0.8807 |
| Red f1 | 0.8809 | 0.9224 | 0.9070 | 0.9123 |
| Red→Green (sum) | 3 | 3 | 2 | 2 |
| No-Light→Green (sum) | 5 | 6 | 5 | 3 |

#### 主対照seed別 / Paired primary-control seeds

| Metric (lightweight-only → candidate) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9285 → 0.9273 | 0.9274 → 0.9316 | 0.9468 → 0.9133 | 0.9342 → 0.9241 |
| 2-point angle MAE (deg) | 7.4796 → 7.8429 | 9.8159 → 9.2956 | 7.5900 → 9.1753 | 8.2952 → 8.7713 |
| 2–5 m RMSE (m) | 0.7115 → 0.7280 | 0.6466 → 0.6394 | 0.7120 → 0.6869 | 0.6900 → 0.6848 |
| No-Light precision | 0.9864 → 0.9834 | 0.9864 → 0.9864 | 0.9865 → 0.9793 | 0.9864 → 0.9831 |
| No-Light recall | 0.9947 → 0.9958 | 0.9916 → 0.9947 | 0.9968 → 0.9968 | 0.9944 → 0.9958 |
| No-Light f1 | 0.9906 → 0.9896 | 0.9890 → 0.9906 | 0.9916 → 0.9880 | 0.9904 → 0.9894 |
| Green precision | 0.9024 → 0.9706 | 0.9722 → 0.9459 | 0.9500 → 0.9429 | 0.9416 → 0.9531 |
| Green recall | 0.8810 → 0.7857 | 0.8333 → 0.8333 | 0.9048 → 0.7857 | 0.8730 → 0.8016 |
| Green f1 | 0.8916 → 0.8684 | 0.8974 → 0.8861 | 0.9268 → 0.8571 | 0.9053 → 0.8705 |
| Red precision | 0.9459 → 0.9481 | 0.8902 → 0.9359 | 0.9726 → 0.9577 | 0.9363 → 0.9472 |
| Red recall | 0.8642 → 0.9012 | 0.9012 → 0.9012 | 0.8765 → 0.8395 | 0.8807 → 0.8807 |
| Red f1 | 0.9032 → 0.9241 | 0.8957 → 0.9182 | 0.9221 → 0.8947 | 0.9070 → 0.9123 |
| Red→Green | 1 → 0 | 0 → 1 | 1 → 1 | 0.666667 → 0.666667 |
| No-Light→Green | 3 → 1 | 1 → 1 | 1 → 1 | 1.66667 → 1 |

#### 外部固定test / ImVisible external test

| Metric | rank1 corrected-mask | lightweight-only | Candidate |
|---|---:|---:|---:|
| Macro F1 | 0.9247 | 0.9200 | 0.9213 |
| No-Light precision | 0.9022 | 0.8967 | 0.8913 |
| No-Light recall | 0.9214 | 0.9095 | 0.9238 |
| No-Light f1 | 0.9116 | 0.9030 | 0.9072 |
| Green precision | 0.9512 | 0.9475 | 0.9506 |
| Green recall | 0.9509 | 0.9491 | 0.9456 |
| Green f1 | 0.9509 | 0.9483 | 0.9481 |
| Red precision | 0.9291 | 0.9215 | 0.9350 |
| Red recall | 0.8948 | 0.8962 | 0.8839 |
| Red f1 | 0.9116 | 0.9086 | 0.9087 |
| Red→Green (sum) | 7 | 2 | 5 |
| No-Light→Green (sum) | 49 | 58 | 51 |

| Metric (lightweight-only → candidate) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| Macro F1 | 0.9309 → 0.9168 | 0.9092 → 0.9238 | 0.9198 → 0.9235 | 0.9200 → 0.9213 |
| No-Light precision | 0.9032 → 0.8871 | 0.8863 → 0.8943 | 0.9005 → 0.8924 | 0.8967 → 0.8913 |
| No-Light recall | 0.9333 → 0.9167 | 0.8905 → 0.9262 | 0.9048 → 0.9286 | 0.9095 → 0.9238 |
| No-Light f1 | 0.9180 → 0.9016 | 0.8884 → 0.9099 | 0.9026 → 0.9102 | 0.9030 → 0.9072 |
| Green precision | 0.9602 → 0.9500 | 0.9351 → 0.9545 | 0.9474 → 0.9474 | 0.9475 → 0.9506 |
| Green recall | 0.9526 → 0.9500 | 0.9474 → 0.9395 | 0.9474 → 0.9474 | 0.9491 → 0.9456 |
| Green f1 | 0.9564 → 0.9500 | 0.9412 → 0.9469 | 0.9474 → 0.9474 | 0.9483 → 0.9481 |
| Red precision | 0.9399 → 0.9261 | 0.9114 → 0.9319 | 0.9132 → 0.9471 | 0.9215 → 0.9350 |
| Red recall | 0.8975 → 0.8730 | 0.8852 → 0.8975 | 0.9057 → 0.8811 | 0.8962 → 0.8839 |
| Red f1 | 0.9182 → 0.8987 | 0.8981 → 0.9144 | 0.9095 → 0.9130 | 0.9086 → 0.9087 |
| Red→Green | 1 → 1 | 0 → 2 | 1 → 2 | 0.666667 → 1.66667 |
| No-Light→Green | 14 → 18 | 25 → 15 | 19 → 18 | 19.3333 → 17 |

#### TFLite fixed test

| Metric | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| Macro F1 | 0.9241 | 0.9241 | 0.9241 |
| 2-point angle MAE (deg) | 8.7713 | 8.7713 | 8.7665 |
| 2–5 m RMSE (m) | 0.6848 | 0.6848 | 0.6849 |
| No-Light precision | 0.9831 | 0.9831 | 0.9831 |
| No-Light recall | 0.9958 | 0.9958 | 0.9958 |
| No-Light f1 | 0.9894 | 0.9894 | 0.9894 |
| Green precision | 0.9531 | 0.9531 | 0.9531 |
| Green recall | 0.8016 | 0.8016 | 0.8016 |
| Green f1 | 0.8705 | 0.8705 | 0.8705 |
| Red precision | 0.9472 | 0.9472 | 0.9472 |
| Red recall | 0.8807 | 0.8807 | 0.8807 |
| Red f1 | 0.9123 | 0.9123 | 0.9123 |
| Red→Green (sum) | 2 | 2 | 2 |
| No-Light→Green (sum) | 3 | 3 | 3 |
| Max image depth p99 error (m) | — | 0.000120 | 0.190259 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean file size MB (decimal) | — | 15.778 | 7.946 |

#### TFLite external test

| Metric | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| Macro F1 | 0.9213 | 0.9213 | 0.9211 |
| No-Light precision | 0.8913 | 0.8913 | 0.8906 |
| No-Light recall | 0.9238 | 0.9238 | 0.9238 |
| No-Light f1 | 0.9072 | 0.9072 | 0.9069 |
| Green precision | 0.9506 | 0.9506 | 0.9506 |
| Green recall | 0.9456 | 0.9456 | 0.9447 |
| Green f1 | 0.9481 | 0.9481 | 0.9476 |
| Red precision | 0.9350 | 0.9350 | 0.9350 |
| Red recall | 0.8839 | 0.8839 | 0.8839 |
| Red f1 | 0.9087 | 0.9087 | 0.9087 |
| Red→Green (sum) | 5 | 5 | 5 |
| No-Light→Green (sum) | 51 | 51 | 51 |

## 考察 / Discussion

主対照（lightweight-only）との差：Macro F1 0.9342 → 0.9241, angle MAE 8.295 → 8.771°, depth RMSE 0.6900 → 0.6848 m, Green precision 0.9416 → 0.9531, recall 0.8730 → 0.8016, Red→Green 2 → 2, No-Light→Green 5 → 3. 誤Green総数は7 → 5。ImVisible fixed test: macro F1 0.9200 → 0.9213, Green recall 0.9491 → 0.9456, false Green 60 → 56. main-onlyとの差は参考であり、構成・深度マスクが異なるため単独要因の効果とはいえない：Macro F1 0.9057 → 0.9241, angle MAE 13.534 → 8.771°, depth RMSE 0.7453 → 0.6848 m, Green precision 0.9268 → 0.9531, recall 0.7857 → 0.8016, Red→Green 3 → 2, No-Light→Green 5 → 3.。誤認識件数は同一画像の3 seed分の予測を合算した値で、独立した危険事象の数ではない。Greenのサンプル数が少なく、固定testの探索的比較は実環境での横断安全性を保証しない。TFLiteはPCのCPU評価であり、スマートフォンの速度・実歩行距離精度は未測定。

Primary comparison (lightweight-only): Macro F1 0.9342 → 0.9241, angle MAE 8.295 → 8.771°, depth RMSE 0.6900 → 0.6848 m, Green precision 0.9416 → 0.9531, recall 0.8730 → 0.8016, Red→Green 2 → 2, No-Light→Green 5 → 3. Macro F1 worsened; angle worsened; depth improved; false-Green total 7 → 5. ImVisible fixed test: macro F1 0.9200 → 0.9213, Green recall 0.9491 → 0.9456, false Green 60 → 56. Main-only comparison is contextual, not an isolated hard-negative or color effect: Macro F1 0.9057 → 0.9241, angle MAE 13.534 → 8.771°, depth RMSE 0.7453 → 0.6848 m, Green precision 0.9268 → 0.9531, recall 0.7857 → 0.8016, Red→Green 3 → 2, No-Light→Green 5 → 3. Counts sum repeated seed-frame predictions, not unique hazardous events. Small Green support and the held-out exploratory comparison do not establish real-world crossing safety. TFLite evaluation used desktop CPU; phone latency and actual walking-distance accuracy are unmeasured.

---

[親ブランチの記録 / Parent branch record](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1)
