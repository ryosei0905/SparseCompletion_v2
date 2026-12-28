# 2026-12-28-signal-supervised-contrastive-v1

## 日本語

### 目的

少数のRed・Greenの特徴を分離し、危険な誤判定を減らせるか検証する。

### 方法

既存の信号特徴256次元に教師あり対照損失を重み0.1で追加する。温度0.1、訓練中の過去256特徴を使用し、クラスごとに平均する。推論時の出力層は対照と同じ。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `supervised-contrastive` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/signal_supervised_contrastive_v1/supervised-contrastive/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 75/71/70。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.3678 | 14.1850 → 13.2176 | 13.8100 → 14.3321 | 13.5340 → 13.9725 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7132 | 0.7519 → 0.7401 | 0.7471 → 0.6897 | 0.7453 → 0.7143 |
| Macro F1 | 0.9039 → 0.9425 | 0.9025 → 0.9058 | 0.9107 → 0.8973 | 0.9057 → 0.9152 |
| No-Light precision | 0.9833 → 0.9865 | 0.9783 → 0.9793 | 0.9783 → 0.9824 | 0.9800 → 0.9827 |
| No-Light recall | 0.9916 → 0.9968 | 0.9968 → 0.9958 | 0.9968 → 0.9958 | 0.9951 → 0.9961 |
| No-Light f1 | 0.9874 → 0.9916 | 0.9875 → 0.9875 | 0.9875 → 0.9890 | 0.9875 → 0.9894 |
| Green precision | 0.9000 → 0.9474 | 0.9375 → 0.9394 | 0.9429 → 0.9143 | 0.9268 → 0.9337 |
| Green recall | 0.8571 → 0.8571 | 0.7143 → 0.7381 | 0.7857 → 0.7619 | 0.7857 → 0.7857 |
| Green f1 | 0.8780 → 0.9000 | 0.8108 → 0.8267 | 0.8571 → 0.8312 | 0.8487 → 0.8526 |
| Red precision | 0.8800 → 0.9733 | 0.9589 → 0.9459 | 0.9571 → 0.9067 | 0.9320 → 0.9420 |
| Red recall | 0.8148 → 0.9012 | 0.8642 → 0.8642 | 0.8272 → 0.8395 | 0.8354 → 0.8683 |
| Red f1 | 0.8462 → 0.9359 | 0.9091 → 0.9032 | 0.8874 → 0.8718 | 0.8809 → 0.9036 |
| Red → Green | 1 → 1 | 1 → 1 | 1 → 1 | 1.00 → 1.00 |
| No-Light → Green | 3 → 1 | 1 → 1 | 1 → 2 | 1.67 → 1.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.9725 | 13.9725 | 13.9690 |
| 2–5 m depth RMSE (m) | 0.7143 | 0.7144 | 0.7142 |
| Macro F1 | 0.9152 | 0.9152 | 0.9152 |
| No-Light precision | 0.9827 | 0.9827 | 0.9827 |
| No-Light recall | 0.9961 | 0.9961 | 0.9961 |
| No-Light f1 | 0.9894 | 0.9894 | 0.9894 |
| Green precision | 0.9337 | 0.9337 | 0.9337 |
| Green recall | 0.7857 | 0.7857 | 0.7857 |
| Green f1 | 0.8526 | 0.8526 | 0.8526 |
| Red precision | 0.9420 | 0.9420 | 0.9420 |
| Red recall | 0.8683 | 0.8683 | 0.8683 |
| Red f1 | 0.9036 | 0.9036 | 0.9036 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 1.3333 | 1.3333 | 1.3333 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 4 | 4 | 4 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000792 | 0.182987 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### 考察
Macro F1 0.9057 → 0.9152; angle MAE 13.5340 → 13.9725°; 2–5 m RMSE 0.7453 → 0.7143 m; Green precision 0.9268 → 0.9337, recall 0.7857 → 0.7857; Red→Green 3→3, No-Light→Green 5→4 (total 8→7). 信号F1は改善、誤Green総数は減少。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行上の問題：学習・評価はexit 0で終了した。 TFLite変換の初回起動はworktreeのGit管理情報が失われていたため失敗した。全既存ファイルを保持して同じコミットに再登録し、不在だった.gitignoreのみ復元した。学習ソース・重み・データ・比較結果の照合を再実施し、再学習なしで6モデルの変換と評価が正常終了した。FP16は全seedで深度の数値一致基準を超えたため、FP32を優先する。

## English

### Purpose

Test whether better separation of scarce Red and Green examples reduces unsafe errors.

### Method

Add a class-balanced supervised contrastive loss of weight 0.1 on the existing 256-dimensional signal feature, using temperature 0.1 and a 256-feature training memory. Inference outputs are unchanged.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `supervised-contrastive` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/signal_supervised_contrastive_v1/supervised-contrastive/<condition>/`. Each seed runs 100 epochs per condition.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 75/71/70; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 14.3678 | 14.1850 → 13.2176 | 13.8100 → 14.3321 | 13.5340 → 13.9725 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7132 | 0.7519 → 0.7401 | 0.7471 → 0.6897 | 0.7453 → 0.7143 |
| Macro F1 | 0.9039 → 0.9425 | 0.9025 → 0.9058 | 0.9107 → 0.8973 | 0.9057 → 0.9152 |
| No-Light precision | 0.9833 → 0.9865 | 0.9783 → 0.9793 | 0.9783 → 0.9824 | 0.9800 → 0.9827 |
| No-Light recall | 0.9916 → 0.9968 | 0.9968 → 0.9958 | 0.9968 → 0.9958 | 0.9951 → 0.9961 |
| No-Light f1 | 0.9874 → 0.9916 | 0.9875 → 0.9875 | 0.9875 → 0.9890 | 0.9875 → 0.9894 |
| Green precision | 0.9000 → 0.9474 | 0.9375 → 0.9394 | 0.9429 → 0.9143 | 0.9268 → 0.9337 |
| Green recall | 0.8571 → 0.8571 | 0.7143 → 0.7381 | 0.7857 → 0.7619 | 0.7857 → 0.7857 |
| Green f1 | 0.8780 → 0.9000 | 0.8108 → 0.8267 | 0.8571 → 0.8312 | 0.8487 → 0.8526 |
| Red precision | 0.8800 → 0.9733 | 0.9589 → 0.9459 | 0.9571 → 0.9067 | 0.9320 → 0.9420 |
| Red recall | 0.8148 → 0.9012 | 0.8642 → 0.8642 | 0.8272 → 0.8395 | 0.8354 → 0.8683 |
| Red f1 | 0.8462 → 0.9359 | 0.9091 → 0.9032 | 0.8874 → 0.8718 | 0.8809 → 0.9036 |
| Red → Green | 1 → 1 | 1 → 1 | 1 → 1 | 1.00 → 1.00 |
| No-Light → Green | 3 → 1 | 1 → 1 | 1 → 2 | 1.67 → 1.33 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.9725 | 13.9725 | 13.9690 |
| 2–5 m depth RMSE (m) | 0.7143 | 0.7144 | 0.7142 |
| Macro F1 | 0.9152 | 0.9152 | 0.9152 |
| No-Light precision | 0.9827 | 0.9827 | 0.9827 |
| No-Light recall | 0.9961 | 0.9961 | 0.9961 |
| No-Light f1 | 0.9894 | 0.9894 | 0.9894 |
| Green precision | 0.9337 | 0.9337 | 0.9337 |
| Green recall | 0.7857 | 0.7857 | 0.7857 |
| Green f1 | 0.8526 | 0.8526 | 0.8526 |
| Red precision | 0.9420 | 0.9420 | 0.9420 |
| Red recall | 0.8683 | 0.8683 | 0.8683 |
| Red f1 | 0.9036 | 0.9036 | 0.9036 |
| Red → Green | 1.0000 | 1.0000 | 1.0000 |
| No-Light → Green | 1.3333 | 1.3333 | 1.3333 |
| Red → Green (sum) | 3 | 3 | 3 |
| No-Light → Green (sum) | 4 | 4 | 4 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.000792 | 0.182987 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

### Discussion
Macro F1 0.9057 → 0.9152; angle MAE 13.5340 → 13.9725°; 2–5 m RMSE 0.7453 → 0.7143 m; Green precision 0.9268 → 0.9337, recall 0.7857 → 0.7857; Red→Green 3→3, No-Light→Green 5→4 (total 8→7). Macro F1 improved, angle MAE worsened, depth improved. False-Green total improved; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: Training and evaluation returned exit 0. The first TFLite launch failed because the worktree Git metadata was missing. All existing files were preserved, the worktree was re-registered at its original commit, and only the missing .gitignore was restored. Source, checkpoint, data and comparison checks passed again; all six export/evaluation runs completed without retraining. FP16 exceeded depth parity tolerance in all seeds; prefer FP32.

Related work / 関連研究: https://arxiv.org/abs/2004.11362
