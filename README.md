# PCGradとmain-onlyの比較 / PCGrad versus main-only

日本語 | [English](#purpose)

## 目的

[補助タスク比較の main-only](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)を対照に、共有エンコーダーで信号・横断歩道・深度の勾配を調整したとき、3タスクのテスト精度がどう変わるかを調べる。距離帯別RMSEの実験で見られた深度と他タスクの成績の変化を踏まえ、保存済み重みの勾配を診断して学習を判断できるようにした。

## 方法

- 学習損失を **深度**、**横断歩道の有無＋4点座標**、**信号** の3群にまとめる。各損失の重みは対照と同じ。4点から求める2中点角度は評価に使う。
- 横断歩道と信号の学習が始まる6エポック目から、同じバッチで3群の勾配を計算し、内積が負のときにPCGradで衝突成分を取り除く。射影は共有エンコーダーに適用する。深度デコーダー、共有の全結合層、各出力ヘッドは従来の合計損失で逆伝播し、その後に従来と同じ全モデルの勾配クリップとAdamWの更新を行う。[PCGrad原論文](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)
- bbox・高さなし、同じ `final` 分割、元の深度欠損マスク、同じデータ順、100エポック、seed 42／43／44、FP32、バッチ32。距離帯別RMSEはPCGradの学習には追加しない。検証セットの共通スコアで採用重みを選び、自前テスト1,074枚で評価する。
- 対照は選んだ教師条件の保存済み重みと評価結果を使う。実行前に、データ、教師、元のソース、選定重みの照合を行う。新規学習側はエポックごとの重みを保存し、中断後は同じ設定で再開できる。
- 診断は保存済み重みに対して訓練画像の順番を揃え、エンコーダーと信号・横断歩道が共有する全結合層の勾配を記録する。重みの更新は行わない。3 seedに共通する保存済みエポックから、既定で最初・中央・最後を選ぶ。勾配がゼロの組は衝突率の分母から外す。

## 実行方法

このブランチのチェックアウトでPowerShellから実行する。共通のデータ・学習結果はリポジトリ本体から参照される。

```powershell
# 4条件の対照とデータを照合
.\START_PCGRAD.cmd --verify --condition all

# GT/rawの保存済みmain-onlyと距離帯別RMSEを同じバッチで診断
.\START_PCGRAD.cmd --diagnose --paired-zoned --condition gt/raw

# main-onlyに限って診断する例
.\START_PCGRAD.cmd --diagnose --condition pseudo/canonical --epoch 100 --batches 20

# GT/rawでPCGradを学習（引数なしもGT/raw）
.\START_PCGRAD.cmd --condition gt/raw

# 複数条件、または全条件
.\START_PCGRAD.cmd --condition gt/raw pseudo/raw
.\START_PCGRAD.cmd --condition all
```

`--condition` には `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` を指定できる。1条件で3学習、`all` で12学習。診断では `--epoch` で複数の保存済みエポックを指定できる。距離帯別RMSEの保存済み対照はGT/rawで利用でき、3 seed・両モデルに同じエポックが存在するときに比較する。既存の中間重みが整理されている場合は100エポック目の比較になることがある。

出力先はリポジトリ本体の `.local/pcgrad_main_only_v1/<条件>/`。診断では `diagnostics/` にバッチ別の勾配と集計を、本学習後は `comparison.csv` と `comparison.json` に、seed別の対照値・PCGrad値・差と、平均・差の標準偏差を保存する。差の定義は「PCGrad − 対照」。

## 結果

4教師条件の照合、GT/rawの保存済み6チェックポイント（main-only・距離帯別RMSEの各3 seed）の診断スモーク、GT/rawとPseudo/canonicalの実データを用いたCUDAでのPCGrad更新スモークを確認した。本学習とテスト比較は実行待ち。

2026-12-16のGT/raw診断では、両モデルの100エポック目を3 seed × 20バッチで比較した。衝突はコサイン類似度が負だった回数。各組は60比較で、すべて有効だった。

| 勾配を測った層 | タスクの組 | main-only 衝突率 | 距離帯別RMSE 衝突率 | 平均コサイン main-only / 距離帯別RMSE |
| --- | --- | ---: | ---: | ---: |
| エンコーダー | 深度・横断歩道 | 23/60（38.3%） | 24/60（40.0%） | +0.0113 / +0.0106 |
| エンコーダー | 深度・信号 | 25/60（41.7%） | 27/60（45.0%） | +0.0187 / +0.0061 |
| エンコーダー | 横断歩道・信号 | 21/60（35.0%） | 18/60（30.0%） | +0.0241 / +0.0246 |
| 共有全結合層 | 横断歩道・信号 | 20/60（33.3%） | 20/60（33.3%） | +0.0252 / +0.0168 |

エンコーダーの3組を合計すると、両モデルとも69/180（38.3%）。負の組だけの平均コサインは、組ごとにmain-onlyで−0.048～−0.033、距離帯別RMSEで−0.050～−0.042。エンコーダーの勾配ノルムの平均は、深度／横断歩道／信号の順に、main-onlyで1.745／0.344／0.00318、距離帯別RMSEで1.761／0.354／0.00281だった。

## 考察

学習終盤では、距離帯別RMSEを加えたときの精度低下を説明できるほど衝突が一貫して増えた証拠は得られなかった。タスク間で観測された違いは、衝突の強さより勾配の大きさの差が目立つ。初期・中盤に同じ傾向があるか、PCGradでテスト精度が改善するかは未確認。

2中点角度MAE、2〜5 m深度RMSE、信号のクラス別適合率・再現率・F1とmacro F1を確認し、seed別の比較から改善と悪化の両方を見る。PCGradの効果はテスト値で判断する。推論の構造・パラメータ数・演算は共通。学習ではタスクごとに勾配を求める分、計算とメモリの負荷が増える。

## Purpose

Measure the effect of shared-encoder PCGrad against the saved, condition-matched [main-only control](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) across signal classification, crossing geometry, and monocular depth. Saved checkpoint diagnostics quantify gradient conflicts before retraining.

## Method

Group the existing weighted losses into depth, crosswalk objectness plus four-point regression, and signal classification. Apply PCGrad to the shared encoder once all three groups are active, from epoch 6. The other parameters backpropagate the ordinary total loss before the common model-wide gradient clipping and AdamW step. Use the same architecture, original depth mask, training order, final split, validation score, 100 epochs, seeds 42/43/44, FP32 and batch size 32. The zoned-RMSE option is a diagnostic for saved checkpoints. PCGrad training uses the original main-only objective. [PCGrad paper](https://proceedings.neurips.cc/paper/2020/hash/3fe78a8acf5fda99de95303940a2420c-Abstract.html)

Run `.\START_PCGRAD.cmd --verify --condition all` to verify the saved controls, `.\START_PCGRAD.cmd --diagnose --paired-zoned --condition gt/raw` to diagnose the matched checkpoints, or `.\START_PCGRAD.cmd --condition gt/raw` to train and compare. The default is GT/raw. The launcher accepts multiple conditions or `all`. Reports are written under `.local/pcgrad_main_only_v1/<condition>/` in the shared checkout.

## Results

All four control protocols were verified. The paired GT/raw diagnostic was smoke-tested on six saved checkpoints. A CUDA training-step smoke test passed with real GT/raw and pseudo/canonical batches. Full training and test results are pending.

The paired GT/raw diagnostic compared epoch 100 for three seeds and 20 matching batches per seed. The table above gives the fraction of negative cosine similarities. Both models had 69 conflicts out of 180 encoder task-pair comparisons (38.3%). Encoder gradient norms averaged 1.745/0.344/0.00318 for depth/crosswalk/signal in main-only and 1.761/0.354/0.00281 with zoned RMSE.

## Interpretation

The epoch-100 measurements did not show a consistent rise in gradient conflicts with zoned RMSE. Gradient magnitude imbalance was more prominent than directional conflict. The diagnostic covers the end of training only. The test effect of PCGrad remains open.

Compare paired two-midpoint angle MAE, 2–5 m depth RMSE, and macro and per-class signal scores across all seeds. Gradient conflict statistics describe training behavior. Held-out test results determine whether the change helps. The inference model and parameter count are identical to main-only; the extra gradient work is incurred during training.
