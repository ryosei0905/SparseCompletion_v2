# 現行の学習手順

[日英README](README.md) は、bbox・高さなしの `main-only` を対照とする現在の仕様を記載しています。

- 起動は `START_ANGLE_NATIVE.cmd`。 `--verify` で学習を開始せずに照合できます。
- 保存先は `.local/angle_native_geometry_main_only_v1/` です。

<details>
<summary>旧設定の手順（bbox・高さあり）</summary>

# 4点を出力しない角度学習の比較

移入元のEfficientNet-B0と既存の深度・信号・横断歩道の有無・bbox・カメラ高さを維持し、4点回帰の出力と座標損失を外す。4点のアノテーションから手前・奥の中点を作り、真値に使用する。ImVisible追加と画像拡張は使わない。

| プロファイル | 幾何の出力と損失 | 重み選定に使う角度 |
| --- | --- | --- |
| `midpoint` | 手前・奥の2中点を直接回帰。座標L1、重み1.0 | 2中点から算出 |
| `angle` | 角度を倍角ベクトルで直接推定。方向損失、重み0.1 | 直接角度 |
| `midpoint-angle` | 2中点と角度を別々に出力し、上の両損失を加える | 2中点から算出。直接角度も別に評価 |

0°と180°を同じ向きとして、画像の実画素スケールで角度を計算する。評価時に方向を定義できない予測は、従来と同じ90°として計上する。共通の角度指標は元のアノテーションの中点線分に対するMAE。重み選定は移入元の検証基準値・スコア・対象エポックを共通にし、角度のみの構成ではスコアに直接角度MAEを使う。

## 起動

引数なしでGT/rawとpseudo/raw、3構成、seed 42／43／44を各100エポック、計18試行を順に実行する。FP32、バッチ32、`final` の既存分割、最初の5エポックの深度のみの学習も維持する。出力する中点は元のend/startの定義に固定するため、4点の並べ替えを変えるcanonical条件は設けない。

```powershell
.\START_ANGLE_NATIVE.cmd
.\START_ANGLE_NATIVE.cmd --condition gt/raw
.\START_ANGLE_NATIVE.cmd --profile midpoint angle --condition pseudo/raw
```

起動前の確認は `--verify`。中断後は同じコマンドで再開し、完了済み試行は保存結果を使う。

## 比較

同じ自前テスト1,074枚で、移入元の4点のみと前ブランチの4点＋角度損失を対照にする。共通の角度MAEと、正解の中点間の長さが32 px未満、32〜64 px未満、64 px以上のMAE・P90・件数を比較する。中点位置は出力がある構成のみ集計し、両方の出力を持つ構成では直接角度と中点由来の角度を併記する。信号のクラス別指標、2〜5 m深度RMSE、横断歩道の有無も比較する。

`.local/angle_native_geometry_v1/<条件>/` に各構成の重みと評価を保存し、同じseedの移入元との差を `comparison.csv` と `comparison.json` に書き出す。

</details>
