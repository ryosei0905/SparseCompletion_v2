# 信号識別 v1　目視済みImVisibleの追加

補助タスク検証の「bboxなし・高さなし・拡張なし」を対照にする。GT/raw、GT/canonical、pseudo/raw、pseudo/canonicalを、同じ深度教師と点順の対照に対応させる。データ拡張を適用せず、信号ヘッドと推論時の構成を共通にする。各条件の対照3 seedは保存結果を再利用し、ImVisibleを追加する構成だけを学習する。

- 自前の `final` は1更新あたり32枚。pseudoでは移入元と同じ疑似深度教師を自前の訓練用画像に使う。深度、信号状態、横断歩道の有無と4点を学習する。
- 外部の訓練画像は目視済みImVisibleのRed 853枚とGreen 1,332枚。信号学習を開始する6エポック目以降、自前データの同じ更新にRed 8枚とGreen 8枚を追加する。各クラス内の抽選は同じバッチ内で重複せず、更新をまたいで画像を再利用する。
- 外部画像は同じエンコーダーと信号ヘッドを通し、3クラスの交差エントロピーを平均して0.5倍する。自前データと外部データの勾配を同じ1回の更新で反映する。外部の処理ではBatchNormの移動統計を更新しない。
- 100エポック × seed 42／43／44、FP32（TF32無効）。自前の検証データと従来の総合スコアで重みを選ぶ。

## 起動

```powershell
.\START_SIGNAL_IMVISIBLE.cmd
```

引数なしで4条件を各3 seed、計12試行で順次実行する。複数条件はスペース区切りで指定できる。プロファイルは `imvisible-red-green` の1種類で、`--profile all` でも選べる。

~~~powershell
.\START_SIGNAL_IMVISIBLE.cmd --profile all --condition gt/raw
~~~

準備状況だけ確認するには `--verify` を付ける。中断後は同じコマンドで保存済みエポックから再開する。比較に使う移入元の基準値と、補助タスク検証の対照結果・重みはローカルに保存済みのものを参照する。

## 評価と保存先

`.local/signal_imvisible_v1/<条件>/` にエポックごとの重みと、選んだ重み・評価結果を保存する。主評価は同じ自前の `final` テスト1,074枚。ルートの比較CSV・JSONに、完了した条件の2中点角度MAE、2〜5 m深度RMSE、信号macro F1とクラス別指標のseed対応差を記録する。

目視済みImVisibleのテスト1,044枚は、対照モデルと追加モデルの両方を信号だけ評価する。自前とは分けて `external_test_results.csv` に書き出す。`signal_comparison.json` には両テストでのクラス別precision・recall・F1、混同行列、Red／No-LightをGreenとした件数を保存する。
