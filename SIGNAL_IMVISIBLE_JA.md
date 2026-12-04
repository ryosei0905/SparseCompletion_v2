# 信号識別 v2　ImVisibleの3クラスを追加

目視済みImVisibleから選ぶ1更新あたりの外部画像を、v1のRed 8枚・Green 8枚から、v2では **Red 4枚・Green 4枚・No-Light 8枚**に変更する。v1で外部テストのNo-Lightを点灯と判定する例が増えたため、外部16枚でのクラス構成を見直す。RedとGreenは、同じseed・エポック・更新でv1が選んだ各8枚のうち先頭4枚を使う。

- 自前の `final` は1更新あたり32枚。同じ単一マルチタスクモデルを使い、bbox・高さのヘッドとデータ拡張は使わない。
- 外部画像は6エポック目から使用し、信号の交差エントロピーだけを加える。外部損失の係数は0.5。外部処理ではBatchNormの移動統計を更新しない。
- GT/raw、GT/canonical、pseudo/raw、pseudo/canonicalに対応する。pseudo条件だけ、自前の訓練分に従来と同じ疑似深度教師を使う。
- 各100エポック、seed 42／43／44、FP32（TF32無効）。自前の検証セットと従来の総合スコアで重みを選ぶ。

## 起動

引数なしで4条件を各3 seed、計12試行で順に実行する。

```powershell
.\START_SIGNAL_IMVISIBLE.cmd
```

選択実行の例。複数条件はスペースで区切る。選べるプロファイルは `imvisible-red-green-no-light` の1種類で、`--profile all` でも選べる。

```powershell
.\START_SIGNAL_IMVISIBLE.cmd --profile all --condition gt/raw
.\START_SIGNAL_IMVISIBLE.cmd --condition gt/raw pseudo/raw
```

確認だけなら `--verify` を付ける。中断後は同じコマンドで再開し、完了済みの結果は再利用する。

## 評価と保存

`.local/signal_imvisible_v2/<条件>/` に各エポックの重みとテスト結果を保存する。自前の `final` テスト1,074枚とImVisibleのテスト1,044枚を分けて評価する。保存済みのImVisible追加なしの結果との比較を、ルートの `comparison.csv` と `comparison.json` に書き出す。

同じ条件のv1の完了結果があれば、`<条件>/vs_v1/` に対応するseedでの自前テスト指標の差分を書き出す。`<条件>/signal_comparison.json` は、自前と外部それぞれのクラス別指標、混同行列、Red／No-LightをGreenとした件数を含む。v1の結果がある条件では、その信号指標も併記する。
