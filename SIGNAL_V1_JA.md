# 信号識別v1

目視修正済みImVisibleを信号教師に加える効果を測るため、自前データのみで学習する対照を用意する。新リポジトリの信号識別系列ではv1と呼び、実装の参照元は旧リポジトリのV14コミット `52eaa9d6586ba2c619badb75d240554f4c984e3c` の **GT/raw＋補助bbox** とする。このモデルと損失を4条件で共通にし、移入元の同じ条件・同じseedと比較する。

| 項目 | 条件 |
| --- | --- |
| 自前データ | 共有 `final` の同一分割。train 3,727枚 / valid 528枚 / test 1,074枚 |
| モデル | EfficientNet-B0＋UNet。深度、信号、有無、4点を学習。bboxは学習時の補助。カメラ高さのヘッドと損失を外す |
| 損失 | 深度SoftDelta 1、objectness BCE 1、信号CE 1、4点L1 5、bbox L1＋CIoU 1、2中点方向の倍角損失0.1 |
| 比較条件 | GT/raw・GT/canonical・pseudo/raw・pseudo/canonical。GTはセンサ深度、pseudoは移入元と同じ保存済み深度教師をtrainで使う。rawは元の点順、canonicalは画像上で正規化した点順 |
| 学習 | seed 42・43・44、各100エポック、FP32、TF32無効。ImageNetエンコーダー＋新規ヘッドから開始 |
| 更新 | 自前32枚／更新。最初の5エポックは深度のみ。その後は全タスク。AdamW、OneCycleLR、最大学習率0.003 |
| 外部データ | ImVisibleからの学習画像は0枚。目視済みImVisibleの同じテスト1,044枚を信号評価に使う |
| 拡張 | 学習・検証・テストとも、追加の画像拡張なし |

旧V14の角度損失を使う。canonicalでも座標損失には正規化した点順を使い、角度の教師には元の名前付き4点から得た方向を使う。重み選択と評価に使う2中点MAEの定義は移入元と揃える。これにより、同じ検証画像・同じ定義で比較できる。補助bboxの出力を外した4出力のPyTorch重みも選定後に保存する。

## 起動

```powershell
.\START_SIGNAL_V1.cmd
```

`--verify` を付けると、学習せずに共有データ・移入元の4条件の結果・疑似教師を検証する。データは `data/` から参照し、現行のConda環境と事前学習キャッシュを使う。目視済みImVisibleの分割記録は `data/annotations/imvisible_reviewed/records.json`。旧V15の記録から、ファイル名・ラベル・分割・ハッシュを引き継いでいる。

引数なしで4条件を順に実行する。各条件は100エポック×3 seedで、全12 run。必要な条件だけを指定できる。

~~~powershell
.\START_SIGNAL_V1.cmd --condition gt/canonical pseudo/raw
~~~

## 重み選定と保存先

移入元GT/rawの100エポック目の検証値3 seed平均を使う。各seedの6～100エポックで、2中点角度MAE・2～5 m深度RMSE・自前信号macro F1の相対改善率を平均し、最大の重みを選ぶ。自前とImVisibleのテストに入る前に、基準値と選定重みを `selection_lock.json` に記録する。

`.local/signal_recognition_v1/` の下にある条件別のフォルダ（`gt_raw`、`gt_canonical`、`pseudo_raw`、`pseudo_canonical`）に、各エポックの重み、学習・検証ログ、テスト結果、4出力の推論用重みを保存する。テストCSVは自前と外部のクラス別precision／recall／F1と混同行列を含む。途中で止めた場合は同じコマンドで最後に保存したエポックから再開する。完了済みの条件は保存済み結果を読み込む。

移入元との対応比較は `comparison_with_import.csv` と `comparison_with_import.json` に保存する。共通の自前テストで、同一条件・同一seedの角度、深度、信号指標と差分を集計する。ImVisibleはv1の信号テスト結果に記録する。
