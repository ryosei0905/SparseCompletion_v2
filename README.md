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

構文検査と `--verify --condition gt/raw --color-profile saturation` が通過。本学習・テスト・実機評価は未実施。

Syntax and GT/raw saturation verification passed. Training, test and device results are pending.

## 考察 / Discussion

色補正が明所のRed/Greenの見え方を助けても、No-Lightの擬似的な発色や深度入力の分布変化を招く可能性がある。クラス別指標、誤 Green 件数、角度MAE、近距離RMSE、保留率をDと同条件で評価する。

Color changes may help faint signals but can also create false colors on No-Light or shift depth inputs. Compare class metrics, unsafe false Green, angle MAE and near-depth RMSE with D.

---

[親ブランチの記録 / Parent branch record](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-29-integrated-signal-mix-hard-negative-v1)
