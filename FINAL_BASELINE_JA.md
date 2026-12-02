# 移入元V3をfinalで再学習する

移入元のコミットは `8230541f3297a2f5d0a592d8d1b840b42096209e`。EfficientNet-B0＋UNetと、単眼深度・信号状態・4点・bbox・横断歩道の有無・高さの学習を引き継ぐ。最初の5エポックは深度のみ、その後は全出力を共同学習する。AdamW、OneCycleLR、最大学習率0.003、SoftDeltaを使う。

| 項目 | 今回の設定 |
| --- | --- |
| データ | `capture_annotation_2026-12-01_final`、train 3,727枚・valid 528枚・test 1,074枚 |
| 教師 | センサーGT、名前順の4点（`GT/raw`） |
| 学習 | 各100エポック、seed 42・43・44、FP32、TF32無効 |
| バッチ | 自前画像32枚。1エポックにつき116更新。残り15枚はシャッフル後の末尾として扱う |
| 自前画像 | 既存の共有ストアを読み取り、再利用。拡張なし |
| ImVisible | 今回の追加なし。後続の追加実験では自前32枚に対し外部16枚を信号教師として使う |

## 起動

PowerShellから実行する。起動時にこのリポジトリ内のConda環境・モデルキャッシュを探し、共有する場合は隣の `SparseCompletion_v1`、旧配置では `SparseCompletion` を参照する。子プロセスにも起動時に選んだPythonの絶対パスが渡る。

```powershell
.\START_FINAL_BASELINE.cmd
.\START_FINAL_BASELINE.cmd --condition gt/raw
.\START_FINAL_BASELINE.cmd --condition gt/canonical pseudo/raw
.\START_FINAL_BASELINE.cmd --condition pseudo/raw pseudo/canonical
```

引数なし、または `--condition all` で4条件を実行する。個別に指定する場合は `--condition` の後に条件を空白区切りで並べる。指定分を `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` の順に実行する。他の3条件は `gt/raw` から検証スコアの基準を読み込む。完了済みの条件は再利用し、中断後は同じ条件を指定すると最後に保存したエポックから再開する。

データの照合だけを実行するには `--verify` を付ける。データは `data/` を通じて両リポジトリで共有する。`data/` がない場合は隣の `SparseCompletion_data/` を使う。別の場所にデータがある場合は `--data-root` に、`annotations/final`、`final/valid`、`shared_data` を備えたディレクトリを指定する。環境やキャッシュの場所は `SPARSECOMPLETION_PYTHON` と `SPARSECOMPLETION_CACHE` で指定できる。[共有データの配置](DATA_LAYOUT_JA.md)

## 重み選定と結果

1. 各seedを100エポックまで学習し、毎エポックの重みと検証値を保存する。
2. 各seedの100エポック目について、検証の2中点角度MAE、2～5 m画像平均深度RMSE、信号macro F1を測り、3 seed平均を各指標の共通基準値にする。
3. 各seedの6～100エポックを比較する。角度と深度は誤差の相対減少率、信号はmacro F1の相対増加率を用い、3つの平均が最大の重みを選ぶ。同点なら早いエポックを選ぶ。
4. 基準値・選定エポック・重みのハッシュを `selection_lock.json` に記録した後、同じテスト1,074枚で選定済み重み3本を評価する。後続の比較も、この基準値を使う。

結果は `.local/final_baseline_gt_raw_100_fp32/` に保存する。各 `seed_*` にエポック別の重み・学習Loss・検証指標・再開状態が残る。中断後は同じコマンドで最後に保存されたエポックから再開できる。テストの出力は `test_results.csv` と `test_summary.json`。テストCSVには短線を除いた角度MAEと各信号クラスのprecision／recall／F1も含む。

## 移入元の4条件比較

```powershell
.\START_FINAL_BASELINE.cmd
```

完了済みの `GT/raw` 3本を検証し、追加で `GT/canonical`、`pseudo/raw`、`pseudo/canonical` の各3 seedを学習する。全4条件で100エポックずつ、合計1,200エポック。すでに完了した300エポックを使うため、追加学習は900エポックとなる。

同じ `final` 分割、FP32、seed 42・43・44、バッチ32、移入元のアーキテクチャ、共通の検証スコアを使う。検証・テストの深度は全条件をセンサーGTで採点し、角度の正解は元の名前付き4点から作る。canonicalの予測角度は推定した上下ペアの中点から算出する。

pseudo条件の教師は、Depth Anything V2 Largeをセンサー値で画像ごとに校正して、trainだけに生成する。両pseudo条件・全seedで同じ教師を使う。生成した教師と各条件の結果は `.local/final_import_grid_100_fp32/` に保存する。4条件が完了すると `comparison_test_results.csv` に全12本、`comparison_test_summary.json` に条件ごとの3 seed平均と標本標準偏差を出力する。中断後は同じファイルを実行する。`--verify` はデータ・保存済み基準・教師モデルのキャッシュを照合する。
