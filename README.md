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

`--verify --condition gt/raw` で入力と構成を確認済み。本学習、テスト、実機評価は未実施。

GT/raw input and configuration verification passed. Training, test and device evaluation are pending.

## 考察 / Discussion

信号に有利でも共有特徴の変化で角度・深度が悪化する可能性がある。同一テストでクラス別 precision・recall・F1、誤 Green 件数、2点角度 MAE、2～5 m 深度 RMSE、モデル容量を比較する。

The shared encoder may trade signal gains for angle or depth losses. Compare class metrics, unsafe false Green, angle MAE, near-depth RMSE and size on the same test set.

---

[親ブランチの記録 / Parent branch record](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-15-integrated-mobile-comparison-v1)
