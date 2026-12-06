# 現行の学習手順

[日英README](README.md) は、bbox・高さなしの `main-only` を対照とする現在の仕様を記載しています。

- 起動は `START_ANGLE_FOUR_POINT.cmd`。 `--verify` で学習を開始せずに照合できます。
- 保存先は `.local/angle_four_point_main_only_v1/` です。

<details>
<summary>旧設定の手順（bbox・高さあり）</summary>

# 4点を使った角度学習の比較 v1

基準は移入元ブランチの同じGT/pseudo・raw/canonical条件。4点座標の出力・損失、bbox、物体の有無、カメラ高さ、信号と深度を全構成で使う。追加の教師は既存の4点から計算し、推論モデルは移入元と同じ構成にする。各条件の移入元3 seedは対照として再利用する。

| 構成 | 4点座標損失 | 2中点座標の追加損失 | 2中点角度の追加損失 |
| --- | --- | --- | --- |
| `four-point-only`（保存済み） | 重み5 | — | — |
| `midpoint` | 重み5 | 重み1.0 | — |
| `angle` | 重み5 | — | 重み0.1 |
| `midpoint-angle` | 重み5 | 重み1.0 | 重み0.1 |

end-point 0・1の平均とstart-point 2・3の平均をそれぞれ求める。中点座標損失は正規化座標の平均L1。角度損失は画像の実画素スケールに直した線分に倍角を使い、線の向きを180°周期で扱う。追加損失は4点が可視の横断歩道に適用し、角度損失では正解線が退化した例を外す。予測線が極端に短い場合の勾配を安定させる。追加損失の係数は初回比較の固定値。canonical条件では4点座標を従来と同様にTL・TR・BL・BR順で学習し、補助損失の計算時にだけ、正解の並べ替え対応を使って、予測点を元のend/start順に戻す。

## 学習と起動

`final` の既存分割、GT/pseudo × raw/canonicalの4条件、FP32、バッチ32、各100エポック、seed 42／43／44。pseudoでは対応する移入元と同一の疑似深度教師を使う。最初の5エポックは移入元と同じ深度ウォームアップ。追加損失は6エポック目から学習する。拡張・ImVisibleを適用しない。保存重みは既存の検証スコアで各seedごとに選ぶ。

```powershell
.\START_ANGLE_FOUR_POINT.cmd
```

引数なしで3構成 × 4条件 × 3 seed、計36試行。`--profile` で損失の構成、`--condition` で深度教師と点順を選べる。同じコマンドで途中から再開し、完了済みの構成は保存済み結果を使う。確認だけなら `--verify`。

```powershell
.\START_ANGLE_FOUR_POINT.cmd --condition gt/raw
.\START_ANGLE_FOUR_POINT.cmd --profile midpoint angle --condition gt/canonical pseudo/canonical
```

## 評価

主指標は、既存と同じ `final` テスト1,074枚で、4点から計算した2中点角度MAE。正解2中点間が32 px未満、32以上64 px未満、64 px以上で、角度MAE、P90、件数、方向が未定義の予測件数を集計する。方向を定義できない予測は移入元の評価と同じ90°の誤差とする。canonicalの角度の評価は移入元と同じ定義で計算する。中点位置の診断には、GTの点の対応を使う。手前と奥それぞれの中点位置誤差、4点位置誤差、信号のクラス別指標、近距離深度RMSEも併記する。

移入元の保存重みには同じテストで追加の診断指標を計算する。各エポック重みと評価は `.local/angle_four_point_v1/<条件>/` に構成別で保存する。同じ条件のフォルダにある `comparison.csv` と `comparison.json` に同じseedでの移入元との差を記録する。短い線の重み変更と独立角度ヘッドは、最初の評価を見て検討する。

</details>
