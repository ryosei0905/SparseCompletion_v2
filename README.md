# 統合マルチタスクモデル V3 / Integrated multitask model V3

[日本語](#v3の設計) · [English](#v3-design-and-training)

## V3の設計

`2026-12-13-integrated-multitask-v3` は、統合V2と同じ画像特徴を使って横断歩道の向きを直接予測するヘッドを追加する。角度系の個別実験では、bbox・高さなしの4点モデルにこのヘッドを追加すると、4点から求めた2中点角度MAEが13.082°から11.677°に改善した。V3ではbboxを使う統合構成でも効果が再現するかを検証する。

| 項目 | 統合V3の設定 |
|---|---|
| 入力・モデル | RGB縦512×横256、EfficientNet-B0、標準深度デコーダー |
| 補助タスク・画像拡張 | bboxあり、カメラ高さなし、画像拡張なし |
| 横断歩道の教師 | 4点座標損失5.0、4点由来の2中点角度損失0.1、直接角度損失1.0 |
| 深度 | 2～5 mのSoftDelta損失を2倍 |
| 信号 | 6エポック目から目視済みImVisible v2を各更新に16枚追加。赤4・青4・無点灯8、信号損失の重み0.5 |
| 学習順 | 自前画像は1エポック目から全タスクを同時学習 |

直接角度ヘッドは各横断歩道スロットについて倍角ベクトルを出力する。角度の正解は従来どおり4点アノテーションのend 0・1とstart 2・3の各中点から求める。角度は水平右向き0°、真上90°の180°周期。新ヘッドは2,056パラメータで、合計5,710,396パラメータ。既存層は同じseedで統合V2と同じ初期値になる。V2の選定重みは対照に使い、V3はImageNet初期値のB0と新規初期化したタスクヘッドから学習する。

### 実行と評価

このブランチの作業フォルダでPowerShellを開く。

```powershell
.\START_INTEGRATED.cmd --verify
.\START_INTEGRATED.cmd --condition gt/raw
```

主比較のGT/rawはseed 42・43・44で各100エポック。FP32（TF32無効）、自前バッチ32、AdamW＋OneCycleLR。データは `final` の固定分割（学習3,727枚、検証528枚、テスト1,074枚）。`--condition gt/raw pseudo/raw` のように複数指定でき、引数なしは全4条件（最大12試行）を実行する。同じ引数で再開する。

検証セットで**2中点由来の角度MAE・2～5 m深度RMSE・信号macro F1**の共通スコアを使って重みを選ぶ。直接角度MAEは独立に記録する。テストでは両方の角度、中心線長別MAE・P90、入口距離、信号のクラス別適合率・再現率・F1、bbox IoUを確認する。ImVisibleの信号評価と青判定しきい値はV2の評価手順に従う。

出力は主チェックアウトの `.local/integrated_multitask_v3/<条件>/`。各エポックの重みと検証履歴は `integrated-v3/` 以下。全対照との比較は `comparison.csv`、対応するV2が完了済みの条件では同じseedの差を `effects/vs-integrated-v2/comparison.csv` に出す。GT/rawの対照となる保存済み統合V2は2中点角度MAE **10.891°**、2～5 m深度RMSE **0.6822 m**、信号macro F1 **0.9150**。V3の結果は本学習後に記録する。

```powershell
# 学習後にFP32・FP16へ変換し、同じテストで評価
.\START_INTEGRATED.cmd --tflite --condition gt/raw
```

`--export-only` を併用すると変換まで実行する。

## V3 design and training

V3 adds the independent doubled-angle head from the four-point angle study to the integrated V2 architecture. It retains four-point coordinates and the derived-angle loss, and adds a direct angle loss at weight 1.0. The head adds 2,056 parameters to the 5,708,340-parameter V2 model. The model still uses EfficientNet-B0, the standard depth decoder, bbox supervision without height, no augmentation, the 2× SoftDelta weight for 2–5 m, and ImVisible v2 signal-only supervision from epoch 6.

V3 starts from the same initialization and uses the same fixed data, batch size 32, FP32, 100 epochs, seeds 42/43/44, and three-task validation score as V2. Run `START_INTEGRATED.cmd --verify` for preflight and `START_INTEGRATED.cmd --condition gt/raw` to start the primary comparison manually. Run without arguments for all four conditions. The report records derived and direct angle MAE separately, and pairs the selected V3 checkpoints with the saved V2 results for matching seeds and conditions. Use `--tflite` after training to export and evaluate FP32 and FP16 models.

---

## 旧ブランチの記録 / Archived instructions

以下の統合V2の起動例は `2026-12-12-integrated-multitask-v2` 用。 The V2 commands below belong to the V2 checkout.

# 統合マルチタスクモデル V2 / Integrated multitask model V2

[日本語](#v2の設計と採用根拠) · [English](#v2-design-and-training)

## V2の設計と採用根拠

`2026-12-12-integrated-multitask-v2` は、移入元の標準モデルを起点に、`final` の個別実験で得た8項目の選定結果を一つのモデルに組み合わせる。入力はRGB縦512×横256。EfficientNet-B0と標準深度デコーダーを使い、信号3クラス、横断歩道の有無・bbox・4点、画素ごとの単眼深度を推定する。角度は4点から求めた手前・奥の中点を結ぶ直線の傾きとする。モデルは5,708,340パラメータ。

| 比較項目 | 採用する設定 | `final` のGT/raw個別実験での根拠 |
|---|---|---|
| 補助タスク | bboxあり・カメラ高さなし | 同じ3指標で集計した平均相対改善率はbboxのみ9.69%、bbox＋高さ9.28%、両方なし8.93%、高さのみ6.26%。 |
| 画像拡張 | なし | 平均相対改善率は拡張なし8.93%、画質拡張8.37%、画質拡張＋反転6.41%。 |
| 信号 | 目視確認済みImVisible v2 | 自前テストの信号macro F1は0.9111。外部なしは0.9057、外部の赤・青のみを使用したv1は0.8999。 |
| 角度 | 4点座標損失＋2中点由来の角度損失0.1 | bbox・高さを含む旧4点実験で2中点角度MAEが11.612°。今回のbboxのみの構成への効果はV2の評価で確認する。 |
| 深度 | 2～5 mのSoftDelta損失を2倍 | 2～5 mの深度RMSEは0.694698 m。入口損失のみは0.719678 m、距離重みなしは0.745333 m。 |
| エンコーダー | EfficientNet-B0 | 平均相対改善率で既存の比較候補中の最高値8.93%。 |
| デコーダー | 標準深度デコーダー | 平均相対改善率は標準8.93%、軽量型7.59%。 |
| 学習順 | 1エポック目から自前データの全タスクを学習 | 平均相対改善率は同時学習9.58%、深度先行8.93%。seed間で結果がばらついたため各seedの差も記録する。 |

表の平均相対改善率は、移入元GT/rawの100エポック目の検証3 seed平均を基準にして、個別実験のテスト3 seed平均から求めた。採用根拠は `auxiliary-task-ablation-v1`、`augmentation-v1`、`signal-imvisible-v2`、`angle-four-point-v2-bbox-height`、`depth-near-range-v1`、`encoder-comparison-v1`、`depth-lightweight-v1`、`pipeline-schedule-v1` の各日付付きブランチにある。統合後の結果はV2の学習後に計測する。

自前画像は各更新32枚。ImVisibleは6エポック目から各更新に16枚（赤4、青4、無点灯8）を加え、重み0.5の信号分類損失を計算する。外部画像を処理するときはエンコーダーのBatchNorm移動統計を固定する。角度損失には4点由来の2中点を使い、角度の周期は180°。中点座標への追加損失、直接角度ヘッド、入口の局所深度損失は省く。

### 学習と評価の手順

このブランチの作業フォルダでPowerShellを開く。起動ファイルは共有データと `teacher-training` 環境を解決する。

```powershell
# データ・構成・保存済みの対照を確認
.\START_INTEGRATED.cmd --verify
# 主比較のGT/rawを実行
.\START_INTEGRATED.cmd --condition gt/raw
# 複数条件を順に実行
.\START_INTEGRATED.cmd --condition gt/raw pseudo/raw
# 全4条件を順に実行
.\START_INTEGRATED.cmd
```

条件は `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical`。1条件につきseed 42・43・44で各100エポック。FP32（TF32無効）、自前バッチ32、AdamW＋OneCycleLR。引数なしは最大12回の学習。中断後は同じ引数で再開する。

各エポックの重みと検証履歴を、主チェックアウトの `.local/integrated_multitask_v2/<条件名>/integrated-v2/` に保存する。移入元GT/rawの100エポック目の検証3 seed平均を参照値に使う。6～100エポックのうち、2中点角度MAE、2～5 m深度RMSE、信号macro F1の平均相対改善率が最大の重みをseedごとに選定する。検証・テストの深度正解値はセンサ深度。`final` は学習3,727枚、検証528枚、テスト1,074枚。別途、目視済みImVisibleのテスト1,044枚を信号のみ評価する。

- `comparison.csv` / `comparison.json` に移入元標準型、`main-only`、`bbox-only`、同条件の保存済みモデルとの差を記録する。角度の中心線長別評価、入口の距離誤差、信号のクラス別適合率・再現率・F1、bboxの平均IoUを含む。対照は `archived_controls.json` に記録する。
- GT/rawでは `effects/vs-integrated-v1/` にV1標準型との差を記録する。旧軽量デコーダー単独の対照も該当条件で比較表に加える。
- `green_threshold_check.json` に、検証セットで決めた青判定しきい値のテスト成績を別途記録する。共通比較と重み選定には通常のargmaxを使う。

```powershell
# 選定済み重みをFP32・FP16 TFLiteへ変換し、自前・外部テストで評価
.\START_INTEGRATED.cmd --tflite --condition gt/raw
```

`--export-only` を併用すると変換まで実行する。TFLiteの結果は実験ディレクトリ内の `tflite/integrated-v2/` と `tflite_test/integrated-v2/` に保存する。スマートフォンでの速度は実機で計測する。

## V2 design and training

V2 integrates eight settings from earlier matched experiments on `final`. One 5,708,340-parameter EfficientNet-B0 model with the standard depth decoder predicts RGB-derived monocular depth, signal state, crossing presence, a box, and four landmarks. Camera height and augmentation are disabled. The orientation is computed from the two midpoints of the four predicted landmarks. Training adds the 180°-periodic angle loss at weight 0.1 to the coordinate loss and doubles the SoftDelta contribution for the 2–5 m range. All tasks train on the 32 local images per step from epoch 1. From epoch 6, 16 reviewed ImVisible images (4 Red, 4 Green, 8 No-Light) contribute only an additional signal loss at weight 0.5.

The launcher accepts any subset of `gt/raw`, `gt/canonical`, `pseudo/raw`, and `pseudo/canonical` via `--condition`. With no arguments, all four conditions run sequentially for up to 12 runs. Each uses 100 epochs, seeds 42/43/44, and FP32 with TF32 disabled. Use `--verify` to check the data and matched archives, and use the same training arguments to resume.

Checkpoints are chosen from epochs 6–100 by the mean relative validation improvement over the fixed imported GT/raw epoch-100 reference, using two-midpoint angle MAE, 2–5 m depth RMSE, and signal macro F1. Output is stored under `.local/integrated_multitask_v2/` in the primary checkout. The report pairs seeds with the imported standard, main-only and bbox-only controls and includes results from the previous integrated standard and decoder-only study when available. Test evaluation includes angle by line length, entrance distance, class-level signal metrics, and mean box IoU. A validation-fitted Green threshold is reported separately from the argmax results. `--tflite` exports and evaluates both FP32 and FP16 models after training, and `--export-only` limits the command to export.

---

# 旧ブランチの統合マルチタスクモデル V1 / Archived integrated multitask model V1

以下のV1手順は `2026-12-11-integrated-multitask-v1` 用。 The V1 commands below belong to the `2026-12-11-integrated-multitask-v1` checkout.

[日本語](#統合の目的と採用根拠) · [English](#integration-design-and-training)

## 統合の目的と採用根拠

単一のスマートフォン向けモデルで、歩行者用信号の状態、横断歩道の角度、単眼深度を推定する。移入元から作った補助タスク比較の `main-only`（EfficientNet-B0、横断歩道の有無と4点、信号、深度）を対照にする。カメラ高さとbboxはモデル出力および損失から外す。

同じ `final` テスト1,074枚、GT/raw、seed 42・43・44の個別比較を主な採用根拠にした。

| 採用する変更 | 個別比較で得た根拠 |
|---|---|
| 4点座標＋中点損失1.0＋角度損失0.1 | 4点から得た2中点の角度MAEが13.534°から12.840°。中点・角度は同じ4点出力に対する損失で、推論用の出力層は増えない。短い中心線（32 px未満）はP90も確認する。 |
| 2～5 mのSoftDelta損失を2倍 | 画素深度RMSEが0.745 mから0.695 m。推定入口位置での2～5 mの距離MAEが1.391 mから1.183 m。距離帯は各条件の学習用深度で判定し、検証・テストは全条件でセンサ深度を基準にする。 |
| 目視済みImVisible v2で信号損失を追加 | 自前テストで信号macro F1が0.906から0.911、青再現率が78.57%から83.33%。青適合率は92.68%から89.74%に低下したため、各クラスの適合率・再現率・F1を並べる。 |
| B0と軽量深度デコーダー | 個別比較でパラメータ数が5,704,228から3,941,668（30.9%減）。GT/rawの入口距離MAEは1.391 mから1.270 m、角度MAEは13.534°から13.981°。標準デコーダーとの精度差を統合後も測る。 |

エンコーダー比較ではB0がGT/raw・pseudo/rawの両方で角度MAE最小。MobileOne-S0は軽量な対抗候補。入力は縦512×横256。GT/rawを主比較とする。bboxのみでは角度改善が約0.03°で青F1が下がり、高さのみでは角度MAEが14.88°に悪化したため、`main-only` の出力構成を使う。明るさ・コントラストと左右反転は、GT/rawで角度と信号を同時に改善しなかったため初回は保留する。入口の局所損失は近距離2倍の条件と別に検証済み。学習順の比較では、初回から全タスクを学習すると近距離RMSEは改善したが角度・信号は後退したため、深度先行スケジュール（6エポック目から全タスク）と自前画像の順序を対照と揃える。

採用元は角度の `2026-12-07-angle-four-point-v1`、深度の `2026-12-08-depth-near-range-v1`、信号の `2026-12-05-signal-imvisible-v2`、軽量デコーダーの `2026-12-09-depth-lightweight-v1`。各ブランチの結果と、今回の段階別の結果を同じGT/raw対照から比較できる。

| `--profile` | 4点＋中点・角度、近距離2倍 | ImVisibleの信号損失 | 深度デコーダー |
|---|---|---|---|
| `geometry-depth` | 適用 | なし | 標準 |
| `integrated-standard` | 適用 | あり | 標準 |
| `integrated-lightweight` | 適用 | あり | 軽量 |

自前画像は各更新32枚。ImVisibleを使う構成では6エポック目から追加の16枚（Red 4、Green 4、No-Light 8）に重み0.5の信号分類損失を適用する。同じ共有エンコーダーと信号ヘッドに勾配を戻す。外部画像のパスではエンコーダーのBatchNorm移動統計を固定し、角度・深度・有無の損失は自前画像で計算する。

## 学習手順

このブランチの作業フォルダでPowerShellを開く。起動ファイルはGit本体から共有データ、既存の `teacher-training` 環境、対照を見つける。

```powershell
# 事前確認
.\START_INTEGRATED.cmd --verify --condition gt/raw
# 主比較を3段階まとめて実行
.\START_INTEGRATED.cmd --condition gt/raw
# 最初の段階だけ
.\START_INTEGRATED.cmd --condition gt/raw --profile geometry-depth
# 第2段階だけ（完了済みの第1段階を比較に使う）
.\START_INTEGRATED.cmd --condition gt/raw --profile integrated-standard
# 条件とプロファイルを複数指定
.\START_INTEGRATED.cmd --condition gt/raw pseudo/raw --profile integrated-standard integrated-lightweight
# 4条件・全3プロファイル
.\START_INTEGRATED.cmd
```

引数なしで全4条件と全3プロファイルを順に実行する。条件は `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical`。各構成は100エポック、seed 42・43・44、FP32（TF32無効）、AdamWとOneCycleLR。1条件・1プロファイルで3回、GT/rawの全段階で9回、全指定で最大36回（3,600エポック）。B0の保存済み対照は対応する教師、点順、seed、データ、重み選定基準を照合して使う。中断後は同じ起動条件で再開する。

結果は主チェックアウトの `.local/integrated_multitask_v1/<条件名>/` に出力する。各プロファイルに全エポックの重み、選定重み、検証履歴、最終評価を保存する。6～100エポックから角度MAE、2～5 m深度RMSE、信号macro F1の共通の検証スコアで重みを選ぶ。各構成を自前1,074枚と目視済みImVisible 1,044枚（信号のみ）で評価する。

- `comparison.csv` と `comparison.json` にB0対照との差を保存する。個別比較の保存済み結果があるGT/rawとpseudo/rawでは、4点に中点・角度損失を加えた条件と近距離2倍だけの条件も同じ表に含める。選定重みを使って中心線長・入口距離の評価を再計測する。`archived_controls.json` に照合した対照を記録する。
- `effects/` に、標準型での角度・深度の組み合わせと各単独条件の差、ImVisible v2追加の差、軽量化の差を、同じseedに揃えて保存する。
- ImVisible v2を使う構成では、自前の検証528枚で3 seed共通の青判定しきい値を選ぶ。B0の検証時の青適合率を下限として、青再現率が最大になる値を選び、自前テストでは固定する。条件を満たす値がなければその旨を記録する。`green_threshold_check.json` に通常のargmaxとしきい値適用後のクラス別指標、赤・無点灯から青への誤りを出力する。共通の重み選定とTFLite比較はargmaxを使う。

第2段階は、第1段階の各seedと同じ初期化・学習条件から学習する。第1段階の学習済み重みは比較に使用する。GT/rawでは `gt_raw/effects/integrated-standard/comparison.csv` に第1段階との差が出る。青の適合率・再現率と赤F1を、2中点角度MAE、2～5 mの深度RMSE、推定入口距離MAE・P90と合わせて確認する。

```powershell
# 学習済みの軽量型をFP32・FP16へ変換し、自前・外部テストで評価
.\START_INTEGRATED.cmd --tflite --condition gt/raw --profile integrated-lightweight
```

`--export-only` を併用すると変換まで実行する。結果は `tflite/<profile>/` と `tflite_test/<profile>/`。スマートフォンでの時間はアプリで実測する。統合後の精度・速度は学習と評価の完了後に記録する。

## Integration design and training

This branch combines the best-supported changes from the matched `final` studies. One EfficientNet-B0 multitask network estimates signal state, crossing orientation from four landmarks, and monocular depth. The baseline is the archived main-only model. The three profiles add midpoint (1.0) and doubled-angle (0.1) losses to four-point regression and double the SoftDelta weight for 2–5 m. The second profile adds ImVisible v2 signal-only batches (4 Red, 4 Green and 8 No-Light at weight 0.5), and the third replaces the standard depth decoder with the 3,941,668-parameter lightweight configuration. Crossing presence remains part of the model. RGB input is 512 × 256 (H × W).

Use `START_INTEGRATED.cmd --verify --condition gt/raw` to verify the comparison, then `START_INTEGRATED.cmd --condition gt/raw` for all three stages. Pass one or more values to `--profile` and `--condition` to narrow the run. With no arguments, all four conditions and three profiles run sequentially (36 new runs at most). The protocol uses 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, batch size 32, and the same depth-first schedule and three-task validation score. Use the same arguments to resume. After training, `--tflite` runs FP32 and FP16 conversion and scores the held-out final and signal-only ImVisible tests. `--export-only` stops after conversion.

Available single-change angle and near-depth runs are verified and reused as same-seed comparisons. The ImVisible profiles also report Green classification with a single threshold fitted across the three validation predictions to maximize recall at the matched B0 validation precision. The threshold is frozen on the final test. Checkpoint selection and the common PyTorch and TFLite comparison use argmax.

Run `START_INTEGRATED.cmd --condition gt/raw --profile integrated-standard` to train only the ImVisible stage. A completed `geometry-depth` run is used for the same-seed comparison under `gt_raw/effects/integrated-standard/`.

---

# スマートフォン向けエンコーダー比較 / Mobile encoder comparison

[日本語](#比較の目的と条件) · [English](#experiment-and-protocol)

## 比較の目的と条件

単一マルチタスクモデルの共有エンコーダーを置き換え、信号識別・横断歩道の角度・単眼深度の精度と端末での実行負荷を比較する。MobileNetV2・V3は横断支援アプリのLYTNet・LYTNetV2、V4は複数のモバイル実行環境を対象とした原論文が根拠。MobileOneは旧V27の検証を自前の固定分割で再確認する。EfficientNet-Lite0は現行B0と同系統のモバイル向け設計を調べる。

| `--encoder` に指定する名前 | モデル全体のパラメータ数 | 比較の役割 |
|---|---:|---|
| `efficientnet_b0` | 5,704,228 | 保存済みのmain-only対照 |
| `mobilenetv3_small_100` | 2,996,424 | LYTNetV2のMobileNetV3系。候補中で最小 |
| `mobilenetv2_100` | 3,874,472 | LYTNet初版のMobileNetV2系 |
| `mobilenetv4_conv_small` | 3,698,184 | CPU・GPUなどの端末実行環境を意識した候補 |
| `mobileone_s0` | 3,978,984（推論用に融合後） | 旧V27のエンコーダーを再比較。学習時は7,193,752 |
| `tf_efficientnet_lite0` | 5,067,688 | EfficientNet系のモバイル向け比較 |

共通条件は `final`（train 3,727枚、valid 528枚、test 1,074枚）、bbox・高さなし、標準深度デコーダー、近距離の追加重みなし、画像入力512×256（縦×横）、`depth-first`、100エポック、seed 42／43／44、FP32（TF32無効）、バッチ32、既存のAdamWとOneCycleLR。深度教師（`gt`・`pseudo`）と4点の並べ方（`raw`・`canonical`）を組み合わせた4条件を選べる。擬似深度は訓練時の深度教師に使い、深度の検証・テストは全条件でセンサ深度を基準にする。エンコーダーごとのImageNet事前学習済み重みを使い、各段の特徴チャネル数に合わせて後段の入力を接続する。同じseedで自前画像の順序を揃える。

**B0は教師・点順・seedが一致する補助タスク比較の保存済み結果を照合して再利用する。** 全条件を実行すると、新規学習は5エンコーダー×4条件×3 seedで計60回、合計6,000エポック。6～100エポックから共通の3タスク検証スコアで重みを選ぶ。比較表には、角度MAEと正解中心線長別のMAE・P90、2～5 mの深度RMSE、入口距離MAE・P90、信号3クラスの適合率・再現率・F1を保存する。

### 学習手順

PowerShellをこのブランチの作業フォルダで開く。既存の `teacher-training` 環境、共有データ、B0対照を使う。起動ファイルはGitの主チェックアウトからデータと対照を見つける。

```powershell
.\START_ENCODER_COMPARISON.cmd --verify
.\START_ENCODER_COMPARISON.cmd
.\START_ENCODER_COMPARISON.cmd --condition gt/raw
.\START_ENCODER_COMPARISON.cmd --condition gt/canonical pseudo/raw --encoder mobilenetv3_small_100 mobileone_s0
```

引数なしで全4条件・全候補を順に実行する。`--condition` には `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` のうち1つ以上を指定でき、`--condition all` でも全条件を選べる。3行目はGT/rawの新規15回、4行目は2条件・2候補の新規12回が上限。どちらにも対応するB0対照が入る。中断した場合は同じコマンドで再開し、完了済みの実験は照合して再利用する。学習結果は主チェックアウトの `.local/encoder_comparison_v1/<条件名>/`（例 `gt_canonical/`）に保存する。`comparison.csv` と `comparison.json` にseed別結果と対照との差を出力し、各モデルのフォルダに学習ログ、検証曲線、エポックごとの重み、選定記録を保存する。

### TFLite変換と評価

```powershell
.\START_ENCODER_COMPARISON.cmd --tflite-smoke
.\START_ENCODER_COMPARISON.cmd --tflite
.\START_ENCODER_COMPARISON.cmd --tflite --condition gt/raw pseudo/raw --encoder mobilenetv3_small_100
```

`--tflite-smoke` では候補ごとに初期化済みモデルを1つ使い、FP32・FP16への変換と検証画像での出力を確認する。`--tflite` は指定した条件・候補の選定重みを変換し、自前テスト1,074枚の成績をPyTorchと照合する。`--export-only` を併用すると変換まで実行する。MobileOneは変換時に畳み込みを融合し、融合前のモデルと出力を比較する。全4条件・6構成・3 seedの選定重みを両形式に変換すると計144ファイルになる。

- `tflite/summary.csv` に形式別の容量と変換検証結果を記録。
- `tflite_test/test_comparison.csv` と `test_mean_by_condition.csv` に同一テストでの精度とPyTorchとの差を記録。
- スマホでは同じ入力・実行経路・設定で比較し、推論時間とカメラ取得から案内開始までの時間を別々に測る。現行のCrossingAssistantで手動選択したモデルはWebView経路で実行される。ネイティブ比較では同じ実行経路に各モデルを登録し、点順とクラス順を照合する。

## Experiment and protocol

Compare six shared encoders in the same traffic signal, crosswalk angle, and monocular depth model under four supervision conditions `gt/raw`, `gt/canonical`, `pseudo/raw`, and `pseudo/canonical`. Within each condition, reuse the archived EfficientNet-B0 main-only control for the matching seed. Hold the `final` split, heads, standard depth decoder, depth-first schedule, FP32 with TF32 disabled, 100 epochs, seeds 42/43/44, and batch size 32 fixed. Each encoder uses its own ImageNet pretrained weights and connects to the same heads through the corresponding feature channels. Select each seed's checkpoint on the same three-task validation score. Depth validation and test use sensor depth in every condition.

Run `START_ENCODER_COMPARISON.cmd --verify` to check the archives and protocol. With no arguments, the launcher covers all four conditions and five new encoders for up to 60 new runs (6,000 epochs). Use `--condition` and `--encoder` with one or more values to select a subset, and rerun with the same arguments to resume. `--tflite-smoke` checks conversion once per selected architecture before training. `--tflite` converts the selected trained weights to FP32 and FP16 and scores them on the fixed 1,074-image test. Results are stored under `.local/encoder_comparison_v1/<condition>/` (for example, `gt_canonical/`) in the primary checkout. Smartphone inference time and camera-to-feedback latency require device measurements on the same app runtime.

[LYTNet](https://arxiv.org/abs/1907.09706) · [LYTNetV2](https://arxiv.org/abs/1909.09598) · [MobileNetV4](https://arxiv.org/abs/2404.10518) · [MobileOne](https://arxiv.org/abs/2206.04040) · [EfficientNet-Lite](https://blog.tensorflow.org/2020/03/higher-accuracy-on-vision-models-with-efficientnet-lite.html)

---


# 深度デコーダーの軽量化 / Lightweight depth decoder

[日本語](#軽量化の学習手順) | [English](#lightweight-decoder-training)

## 軽量化の学習手順

**目的**　EfficientNet-B0を共有する単一マルチタスクモデルで、深度デコーダーの軽量化が精度とモデル規模に及ぼす効果を調べる。対照には補助タスク検証の等重み `main-only` のうち、教師・点順・seedが同じ保存済み結果を使う。両モデルは等重みSoftDeltaと、4点座標・信号・横断歩道の有無の同一損失で学ぶ。

| モデル | 深度デコーダー | 全パラメータ数 | 評価の取得方法 |
|---|---|---:|---|
| 従来型 | 特徴を連結し、通常の3×3畳み込みを2回適用 | 5,704,228 | 保存済みの3 seedを使用 |
| 軽量型 | 1×1で射影した特徴を加算し、depthwise 3×3＋pointwise 1×1畳み込みで処理 | 3,941,668 | 各条件で3 seedを新規学習・評価 |

軽量型は旧SparseCompletion_v1の[V29の `LightUp`](https://github.com/ryosei0905/SparseCompletion_v1/blob/2026-11-30-single-encoder-v29-paired-mobile-refinement/v27_mobile.py)を参考に、v2 `main-only` の深度デコーダー `up1`～`up4` を置き換えた。各段の出力チャネル数（256、128、64、32）と双線形アップサンプリングは共通。追加の畳み込み層の初期化乱数を分け、共有エンコーダー、深度出力層、4点・信号・有無のヘッドの初期値を既存対照と揃える。入力は縦512×横256。学習は `final`（3,727 / 528 / 1,074枚）、100エポック、seed 42・43・44、FP32（TF32無効）、バッチ32。画像順と検証スコアによる重み選定は対照と共通。

```powershell
# GT/rawだけ学習
.\START_DEPTH_LIGHTWEIGHT.cmd --condition gt/raw
# 条件を複数選択
.\START_DEPTH_LIGHTWEIGHT.cmd --condition gt/canonical pseudo/raw pseudo/canonical
# 全4条件を学習
.\START_DEPTH_LIGHTWEIGHT.cmd
# データと対応する対照を確認
.\START_DEPTH_LIGHTWEIGHT.cmd --condition gt/raw --verify
```

引数なし・`--condition all` は `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` を順に実行する。学習・新規評価は軽量型のみ。1条件で100エポック×3 seed、全条件で計1,200エポック。中断後は同じコマンドで再開し、各エポックの重み、検証ログ、選定重みを保存する。完了済みの条件は保存結果を照合して再利用する。

**結果と評価**　パラメータ数は **30.9%削減**。軽量型の本学習は開始待ち。条件別の `.local/depth_lightweight_v1/<condition>/comparison.csv` と `comparison.json` で、2～5 m深度RMSE、角度MAE、信号クラス別指標、入口MAE・P90を確認できる。従来型の入口指標は対応する保存記録がある条件で比較し、それ以外では軽量型の値だけを掲載する。選定重みのファイル容量は `model_sizes.json` に出力する。

```powershell
# 学習後に軽量型GT/rawの選定重みをTFLiteに変換する
.\START_DEPTH_LIGHTWEIGHT.cmd --condition gt/raw --export --seed 42
```

変換には既存のConda環境 `sparsecompletion-v5-convert` を使用する。別の変換用Pythonは環境変数 `SPARSECOMPLETION_CONVERTER` で指定できる。FP32・FP16のTFLite、変換前との数値差、同じテストでの精度、PC CPU（4スレッド）の呼び出し時間の中央値・P90を、条件フォルダの `tflite/seed_<seed>/` に出力する。

## Lightweight decoder training

Train only the lightweight arm and reuse archived uniform-loss main-only control results for the same GT/pseudo and raw/canonical conditions. The four depth upsampling blocks follow the old SparseCompletion_v1 V29 `LightUp` design, using projected additive skips and depthwise separable convolutions. Non-decoder initialization, losses, split, 100 epochs, seeds 42/43/44, FP32 and batch size 32 are matched. Parameter count drops from 5,704,228 to 3,941,668.

Run `START_DEPTH_LIGHTWEIGHT.cmd` for all four conditions or use `--condition gt/raw` (one or more values). Use `--verify` for preflight and repeat the same command to resume. Use `--condition gt/raw --export --seed 42` to export only the selected lightweight checkpoint as FP32 and FP16 TFLite.

## 先行した入口損失の検証 / Earlier entrance depth experiment

この節の実行・再開には `2026-12-09-depth-entrance-loss-v1` を使う。Run or resume this earlier experiment from that branch.

[日本語](#入口損失の学習手順) | [English](#entrance-loss-training)

## 入口損失の学習手順

**目的**　等重みの全画面深度損失に入口の局所損失だけを追加し、実際の案内に使う入口距離を改善できるかを確かめる。対照は補助タスク検証の `main-only` の同一条件・同一seed。共通の4点座標・信号・横断歩道の有無の出力を使う。

**入口損失**　正解ラベルの手前側2点の中点で最大9×9画素を切り出す。有効な教師画素が10個以上、かつその深度中央値が2 m以上5 m未満の対象に限り、同じ窓の予測深度中央値との誤差をSmooth L1（`beta=0.5 m`、損失係数1.0）で学ぶ。窓は画像内に切り詰める。GTはセンサ深度、pseudoは元の較正済み擬似深度を教師に使う。canonicalでも正解アノテーションの手前側2点から同じように窓を作る。局所項は最初のエポックから加え、全画面のSoftDeltaは等重みとする。推論時は同じ出力とモデル構造を使う。

```powershell
# 今回まず比較するGT/raw
.\START_DEPTH_ENTRANCE.cmd --condition gt/raw
# 指定条件の確認のみ
.\START_DEPTH_ENTRANCE.cmd --condition gt/raw --verify
# 全4条件
.\START_DEPTH_ENTRANCE.cmd
# 複数条件を選択
.\START_DEPTH_ENTRANCE.cmd --condition gt/canonical pseudo/raw pseudo/canonical
```

引数なし、または `--condition all` は `gt/raw`、`gt/canonical`、`pseudo/raw`、`pseudo/canonical` を順に実行する。1条件は100エポック×3 seed、全4条件は計1,200エポック。seed 42・43・44、FP32、バッチ32、`final`（3,727 / 528 / 1,074枚）、検証スコアによる重み選定は従来と共通。中断後は同じコマンドで再開できる。完了済みの条件は保存済み重みとテスト結果を検証して再利用する。Python、共有データ、および等重み対照は既存の環境・記録を使う。

**結果と考察**　入口損失の本学習は開始待ち。比較表は `.local/depth_entrance_loss_v1/<condition>/comparison.csv` と `comparison.json`。推定入口位置の距離MAE・P90を主に見て、正解入口位置での誤差、2～5 m深度RMSE、角度MAE、信号クラス別の適合率・再現率・F1を同じテストで確認する。全条件の深度評価は実センサを基準とする。

## Entrance loss training

The entrance-only arm adds Smooth L1 supervision on the predicted depth median around the labelled near-side midpoint to the uniform full-image SoftDelta loss. The clipped patch has a radius of four pixels. It is eligible when at least ten valid reference pixels are present and their median depth lies in `[2, 5)` m. Use sensor targets for GT and the same calibrated targets as the pseudo control for pseudo conditions. The model architecture and the inference path are shared with the uniform control.

Run `START_DEPTH_ENTRANCE.cmd --condition gt/raw` for the planned first comparison, or omit the argument to run all four conditions. Multiple condition names can be listed after `--condition`. Append `--verify` to check inputs and reuse the same command to resume. The common protocol uses 100 epochs per seed, seeds 42/43/44, FP32, batch size 32 and the original validation score. Weighted-run results are pending. Per-condition entrance and multitask comparisons are saved under `.local/depth_entrance_loss_v1`.

## 先行した近距離重みの検証 / Earlier near-range weighting experiment

この節の実行・再開には `2026-12-08-depth-near-range-v1` を使う。Run or resume this earlier experiment from that branch.

[日本語](#近距離実験の学習手順) | [English](#near-range-training-instructions)

## 近距離実験の学習手順

**目的**　単一マルチタスクモデルで、2～5 mの深度誤差を減らせるかを検証する。GT/pseudoとraw/canonicalを組み合わせた各条件で、角度と信号への影響もseedごとに比較する。

**方法**　教師深度が `2.0 m以上・5.0 m未満` の画素を2倍、ほかの有効画素を1倍とする。GT条件の範囲判定にはセンサ値、pseudo条件には従来と同じ較正済み擬似深度を使う。pseudoで教師が欠落した画像は従来どおり深度損失の対象から外す。元のSoftDelta損失の対数残差分散、BerHu、許容差を超える誤差に同じ画素重みを適用する。平均項は重みの合計で正規化し、分散は等重みの場合に元の標本分散に一致するよう補正する。外側の深度タスク係数、4点座標・信号・有無の損失、モデル構造は対応する対照と共通。

- 対照は `2026-12-01-auxiliary-task-ablation-v1` の保存済み `main-only`。同じ教師・点順・seedの重みを、データ、選定基準、ハッシュを照合して再利用する。pseudoでは既存の学習用擬似深度も照合する。
- `final` の train 3,727枚、valid 528枚、test 1,074枚を使用。seed 42・43・44、各100エポック、FP32（TF32無効）、バッチ32。1条件は3回で計300エポック、全4条件は12回で計1,200エポック。
- 重みは従来と同じ検証スコアで選ぶ。移入元GT/rawの100エポック目の3 seed平均に対する、2中点角度MAE・2～5 m深度RMSE・信号macro F1の相対改善率の平均を使う。

```powershell
.\START_DEPTH_NEAR_RANGE.cmd --verify
.\START_DEPTH_NEAR_RANGE.cmd
.\START_DEPTH_NEAR_RANGE.cmd --condition gt/raw
.\START_DEPTH_NEAR_RANGE.cmd --condition gt/canonical pseudo/raw pseudo/canonical
```

`--verify` は指定条件のデータ・対照重み・CUDAを確認する。引数なし、または `--condition all` で全4条件を順に学習する。中断後は同じコマンドで再開する。各エポックの重み、検証ログ、選定重み、最終テストを保存し、完了済みの条件は重みとテスト記録を検証して再利用する。

データは `data` または隣接する `SparseCompletion_data` を使う。別の場所の場合は `--data-root <path>` を指定する。Pythonは既存の `teacher-training` 環境を使う。場所を指定する場合は環境変数 `SPARSECOMPLETION_PYTHON` を設定する。対照と検証スコアの元記録は既存の `.local` に必要。

**評価と出力**　角度・信号の通常指標と距離帯別RMSEを `.local/depth_near_range_v1/<condition>/comparison.csv` と `comparison.json` に保存する。フォルダ名は `gt_raw`、`gt_canonical`、`pseudo_raw`、`pseudo_canonical`。差分は同じ条件・seedの対照を引いた値。valid/testの深度評価は全条件で実センサを基準にする。入口距離MAE・P90・件数は、2～5 mの入口について正解位置と推定位置の両方で報告する。入口は名前付きの手前側2点の中点で、canonicalではテスト時だけラベルの点順対応を使って取り出す。センサ正解は0.5 m以上の有効画素の最大9×9近傍の中央値。推定深度も各位置の最大9×9近傍で読む。入口指標はラベル付き対象の診断で、実機での対象選択や通知は評価に含まれない。

**先行実験の結果**　GT/rawの2～5 m RMSEは0.745→0.695 m、推定入口MAEは1.391→1.183 m。pseudo/rawの2～5 m RMSEは1.401→1.385 m、推定入口MAEは2.066→2.015 m。各3 seedのテスト平均。

## Near-range training instructions

**Objective.** Test whether weighting depth targets in `[2, 5)` metres improves near-range depth in each of the four GT/pseudo × raw/canonical conditions, and measure the effect on crosswalk orientation and pedestrian-signal classification.

**Method.** Use weight 2 in the target range and 1 at other valid pixels, based on the sensor target in GT or the calibrated teacher target in pseudo. Apply the weights to the original SoftDelta terms. Reuse the matched `main-only` control for each condition with the same architecture, task coefficients, `final` split (3,727/528/1,074), 100 epochs, seeds 42/43/44, FP32 without TF32, batch size 32, and three-task validation score. Depth is evaluated against sensor readings in every condition. The experiment adds three runs per condition.

Run `START_DEPTH_NEAR_RANGE.cmd` to train all four conditions, or pass one or more names with `--condition`, such as `--condition gt/raw pseudo/raw`. Add `--verify` to check inputs and archived controls without training. Rerun the same command to resume. Set `SPARSECOMPLETION_PYTHON` to override the existing training environment, or pass `--data-root <path>` to override the dataset location.

Results are saved in one folder per condition under `.local/depth_near_range_v1`. The paired comparison includes distance-band depth errors, axial angle error, per-class signal metrics and entrance diagnostics. For canonical entrance diagnostics, match the canonical prediction slots back to named points using the test annotation order. For GT/raw, the 2–5 m RMSE improved from 0.745 to 0.695 m and predicted-entrance MAE from 1.391 to 1.183 m. The corresponding pseudo/raw results were 1.401 to 1.385 m and 2.066 to 2.015 m.

## 比較に用いる補助タスク検証 / Control experiment

[日本語](#日本語の学習記録) | [English](#training-summary-in-english)

## 学習手順 / How to train

### 準備 / Prerequisites

PowerShellでこのリポジトリのルートを開きます。CUDAが使えるPCで、Condaの `teacher-training` 環境と [共有データ](DATA_LAYOUT_JA.md) を用意します。起動ファイルはこのリポジトリ内の環境、次に隣の `SparseCompletion_v1` 内の環境を探します。別の場所にある場合は `SPARSECOMPLETION_PYTHON`・`SPARSECOMPLETION_CACHE`、データの場所は `--data-root` で指定できます。

移入元の全4条件の選定重み・テスト結果を用意します。新たに学ぶ構成は `main-only`、`bbox-only`、`height-only` です。

Open the repository root in PowerShell on a CUDA-capable machine. Prepare the `teacher-training` Conda environment and the [shared dataset](DATA_LAYOUT_JA.md). The launcher looks for the environment in this repository and then in the sibling `SparseCompletion_v1` directory. Use `SPARSECOMPLETION_PYTHON`, `SPARSECOMPLETION_CACHE`, and `--data-root` for custom locations.

Restore the selected weights and test records for all four imported conditions. The new variants are `main-only`, `bbox-only`, and `height-only`.

### 切り替えと事前確認 / Switch and verify

実行中の学習が終了してから切り替えてください。 `--verify` ではデータと必要な保存済み結果を照合します。

Wait for any running experiment to finish before switching branches. `--verify` checks the data and required saved results without training.

```powershell
git fetch origin
git switch 2026-12-01-auxiliary-task-ablation-v1
if ($LASTEXITCODE -eq 0) { .\START_AUX_ABLATION.cmd --verify --variant main-only --condition gt/raw }
```

### 学習開始 / Start training

事前確認が通ったら、次のうち実行したい範囲のコマンドを1行選びます。各試行は100エポック、seed 42・43・44で実行します。

After preflight passes, choose one command below. Each selected configuration runs for 100 epochs with seeds 42, 43, and 44.

```powershell
.\START_AUX_ABLATION.cmd --variant main-only --condition gt/raw # GT/raw の例 / GT/raw example
.\START_AUX_ABLATION.cmd --variant main-only bbox-only --condition gt/raw pseudo/raw # 複数条件 / Multiple conditions
.\START_AUX_ABLATION.cmd # 新規3構成×4条件×3 seed（最大36試行） / three new variants × four conditions × three seeds (up to 36 runs)
```

### 再開と保存先 / Resume and outputs

中断後は同じブランチで同じコマンドを再実行します。保存済みの状態から再開し、同じ設定で完了している条件は再利用します。保存先は `.local/auxiliary_task_ablation_v1/`。評価は 構成・条件フォルダの `test_results.csv` と、実験ルートの `comparison.csv` / `comparison.json` で確認できます。

Rerun the same command on the same branch to resume from its saved state. Completed runs with matching settings are reused. Outputs are under `.local/auxiliary_task_ablation_v1/`. See per-variant test CSVs and `comparison.csv` / `comparison.json` in the experiment root for the evaluation.

## 日本語の学習記録

### 目的

横断歩道の矩形とカメラ高さを補助タスクにして学習する価値を、bboxと高さの個別の寄与に分けて測る。

### どんな学習を行ったか

[移入元の再学習](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main)を対照として、bboxと高さの出力・損失の有無を比較した。全構成で単眼深度、信号状態、横断歩道の有無と4点を学習し、推定4点から2中点角度を計算した。

構成は `main-only`（両方なし）、`bbox-only`、`height-only`、`bbox-and-height`（両方あり、移入元の結果を使用）。モデルの共有部分、データ、初期化、最適化、深度ウォームアップ、検証スコアをそろえた。角度の追加損失、画像拡張、ImVisible追加は使用していない。

**実行済み**は新規3構成×4条件×3 seedの36試行。両方ありの12試行は移入元から再利用。

共通条件は `final`（訓練3,727枚・検証528枚・テスト1,074枚）、各100エポック、seed 42／43／44、FP32（TF32無効）、自前画像32枚／更新。各seedの重みは検証の角度MAE、2〜5 m深度RMSE、信号macro F1を使う共通スコアで選定した。

### 結果

同じ `final` テストにおけるseed 42・43・44の平均。―は対象の出力や指標がないことを示す。

| 条件 | 構成 | 2中点角度MAE (°) | 2–5 m RMSE (m) | 信号macro F1 | 4点誤差 (px) | 横断歩道の有無 F1 |
| --- | --- | --- | --- | --- | --- | --- |
| gt/raw | main-only | 13.534 | 0.745 | 0.9057 | 47.46 | 0.9076 |
| gt/raw | bbox-only | 13.506 | 0.724 | 0.9006 | 41.21 | 0.9172 |
| gt/raw | height-only | 14.878 | 0.744 | 0.9107 | 50.64 | 0.8980 |
| gt/raw | bbox-and-height | 13.719 | 0.723 | 0.9014 | 43.40 | 0.9210 |
| gt/canonical | main-only | 15.927 | 0.736 | 0.8840 | 45.47 | 0.9162 |
| gt/canonical | bbox-only | 14.114 | 0.711 | 0.8970 | 39.82 | 0.9170 |
| gt/canonical | height-only | 14.433 | 0.736 | 0.9049 | 45.79 | 0.9001 |
| gt/canonical | bbox-and-height | 14.673 | 0.726 | 0.9016 | 39.23 | 0.9176 |
| pseudo/raw | main-only | 9.386 | 1.401 | 0.9410 | 32.07 | 0.9376 |
| pseudo/raw | bbox-only | 8.310 | 1.410 | 0.9286 | 29.40 | 0.9396 |
| pseudo/raw | height-only | 9.596 | 1.412 | 0.9400 | 32.23 | 0.9345 |
| pseudo/raw | bbox-and-height | 8.836 | 1.395 | 0.9264 | 29.10 | 0.9424 |
| pseudo/canonical | main-only | 11.416 | 1.407 | 0.9350 | 30.45 | 0.9320 |
| pseudo/canonical | bbox-only | 10.642 | 1.383 | 0.9409 | 28.38 | 0.9460 |
| pseudo/canonical | height-only | 11.230 | 1.391 | 0.9369 | 30.97 | 0.9306 |
| pseudo/canonical | bbox-and-height | 11.434 | 1.389 | 0.9369 | 29.59 | 0.9301 |

| 条件 | 構成 | bbox IoU | 高さMAE (cm) |
| --- | --- | --- | --- |
| gt/raw | bbox-only | 0.4839 | — |
| gt/raw | height-only | — | 13.60 |
| gt/raw | bbox-and-height | 0.4893 | 14.08 |
| gt/canonical | bbox-only | 0.4770 | — |
| gt/canonical | height-only | — | 13.37 |
| gt/canonical | bbox-and-height | 0.5099 | 13.19 |
| pseudo/raw | bbox-only | 0.6291 | — |
| pseudo/raw | height-only | — | 13.03 |
| pseudo/raw | bbox-and-height | 0.6363 | 12.56 |
| pseudo/canonical | bbox-only | 0.6145 | — |
| pseudo/canonical | height-only | — | 12.69 |
| pseudo/canonical | bbox-and-height | 0.5945 | 13.15 |

### 考察

高さを外したままbboxを加えると、4点の座標誤差は4条件すべてで減少した。角度はGT/rawで13.534°→13.506°とほぼ同じで、GT/canonicalとpseudo/rawでは改善幅が大きかった。高さ単独の角度・信号への寄与は条件で変わった。bboxの効果は座標精度に一貫して現れ、角度への効果は深度教師・点順別に見る必要がある。

## Training summary in English

### Purpose

Isolate the contribution of bounding-box and camera-height supervision to the main tasks.

### Training

We used the [retrained import](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) as the control and toggled the bounding box and camera height heads and losses. Every variant learns depth, signal state, crosswalk presence, and four corners. The angle is computed from the two midpoints derived from the predicted corners.

The variants were `main-only`, `bbox-only`, `height-only`, and `bbox-and-height` (the imported control). Shared model initialization, data, optimization, depth warm-up, and checkpoint scoring were held constant. All variants used the original images from `final` and derived angles at evaluation.

**Completed** 36 new runs across three variants, four conditions, and three seeds, using the 12 imported runs as controls.

All runs use the `final` split (3,727 train, 528 validation, 1,074 test), 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, and 32 in-house images per update. Each seed uses the shared validation score for checkpoint selection, combining angle MAE, 2–5 m depth RMSE, and signal macro F1.

### Results

Mean over seeds 42, 43, and 44 on the same final test split. A dash marks an unavailable output or metric.

| Condition | Profile | Midpoint angle MAE (°) | 2–5 m RMSE (m) | Signal macro F1 | Corner error (px) | Presence F1 |
| --- | --- | --- | --- | --- | --- | --- |
| gt/raw | main-only | 13.534 | 0.745 | 0.9057 | 47.46 | 0.9076 |
| gt/raw | bbox-only | 13.506 | 0.724 | 0.9006 | 41.21 | 0.9172 |
| gt/raw | height-only | 14.878 | 0.744 | 0.9107 | 50.64 | 0.8980 |
| gt/raw | bbox-and-height | 13.719 | 0.723 | 0.9014 | 43.40 | 0.9210 |
| gt/canonical | main-only | 15.927 | 0.736 | 0.8840 | 45.47 | 0.9162 |
| gt/canonical | bbox-only | 14.114 | 0.711 | 0.8970 | 39.82 | 0.9170 |
| gt/canonical | height-only | 14.433 | 0.736 | 0.9049 | 45.79 | 0.9001 |
| gt/canonical | bbox-and-height | 14.673 | 0.726 | 0.9016 | 39.23 | 0.9176 |
| pseudo/raw | main-only | 9.386 | 1.401 | 0.9410 | 32.07 | 0.9376 |
| pseudo/raw | bbox-only | 8.310 | 1.410 | 0.9286 | 29.40 | 0.9396 |
| pseudo/raw | height-only | 9.596 | 1.412 | 0.9400 | 32.23 | 0.9345 |
| pseudo/raw | bbox-and-height | 8.836 | 1.395 | 0.9264 | 29.10 | 0.9424 |
| pseudo/canonical | main-only | 11.416 | 1.407 | 0.9350 | 30.45 | 0.9320 |
| pseudo/canonical | bbox-only | 10.642 | 1.383 | 0.9409 | 28.38 | 0.9460 |
| pseudo/canonical | height-only | 11.230 | 1.391 | 0.9369 | 30.97 | 0.9306 |
| pseudo/canonical | bbox-and-height | 11.434 | 1.389 | 0.9369 | 29.59 | 0.9301 |

| Condition | Profile | BBox IoU | Height MAE (cm) |
| --- | --- | --- | --- |
| gt/raw | bbox-only | 0.4839 | — |
| gt/raw | height-only | — | 13.60 |
| gt/raw | bbox-and-height | 0.4893 | 14.08 |
| gt/canonical | bbox-only | 0.4770 | — |
| gt/canonical | height-only | — | 13.37 |
| gt/canonical | bbox-and-height | 0.5099 | 13.19 |
| pseudo/raw | bbox-only | 0.6291 | — |
| pseudo/raw | height-only | — | 13.03 |
| pseudo/raw | bbox-and-height | 0.6363 | 12.56 |
| pseudo/canonical | bbox-only | 0.6145 | — |
| pseudo/canonical | height-only | — | 12.69 |
| pseudo/canonical | bbox-and-height | 0.5945 | 13.15 |

### Interpretation

Adding bbox with height disabled lowered corner error in all four conditions. Angle MAE barely changed in GT/raw (13.534° to 13.506°) and fell more in GT/canonical and pseudo/raw. The effect of height alone varied by condition. The bbox benefit was consistent for corner localization, while its impact on angle depended on depth supervision and corner order.

## 詳細設定と評価記録 / Detailed protocol and evaluation

- [`START_AUX_ABLATION.cmd`](START_AUX_ABLATION.cmd) · [手順と詳細設定 / Detailed protocol and commands](AUX_ABLATION_JA.md)
- [集計 / Summary](reports/final_runs/auxiliary_task_ablation_v1/comparison.csv)
- [全実験一覧 / Experiment index](https://github.com/ryosei0905/SparseCompletion_v2/tree/main)

<details>
<summary>旧データでの移入元記録 / Archived upstream experiments on the original split</summary>

## English

### 1. Goal
A lightweight multi-task network (`model.py`, `MultiTaskNet`) for pedestrian assistance from a phone camera (portrait, 512×256), targeting Android (ONNX → TFLite). From one image it predicts:

- **Metric depth** (UNet decoder, 0–20 m)
- **Zebra-crossing bbox + objectness** (up to 4 slots)
- **4 corner keypoints** per crossing
- **Traffic light state**: No-Light / Green / Red
- **Camera height**

### 2. Data (v3)
- 5,000 frames from the Roboflow COCO export (`Zebra Crossing Annotation Ver.2`), each with uint16-mm sensor depth (`depth&imu data baru november 3`). 3,600 crossing objects, 2,011 frames without a crossing. Camera heights are 120–160 cm.
- Image-to-depth sync verified by `frame_id`. **IMU is not used.**
- The split is **by recording session** (seed 42), so test sessions are never seen in training:

  | Split | Frames | Sessions |
  |---|---|---|
  | Train | 3,487 | 180 |
  | Val | 541 | 26 |
  | Test | 972 | 51 |

- Pseudo depth: Depth-Anything-V2-Large (relative), calibrated **per frame** to that frame's GT with a degree-2 polynomial. Mean calibration MAE is 1.28 m.

### 3. Experiment design (2×2 grid)

| | Keypoints `raw` (annotation order) | Keypoints `canonical` (TL, TR, BL, BR) |
|---|---|---|
| **Depth `gt`**: loss on sensor depth, valid pixels only | `gt_raw` | `gt_canonical` |
| **Depth `pseudo`**: loss on Depth-Anything pseudo labels, all pixels | `pseudo_raw` | `pseudo_canonical` |

- **Canonical corner order** (`kpt_order.py`):
  1. Sort the 4 points clockwise around their centroid.
  2. The top edge is the adjacent pair with the smallest mean y; its left end is TL.
  3. Output order is [TL, TR, BL, BR].

  Raw annotations follow a consistent TL/TR/BL/BR order in only ~70% of objects. The common bbox-center quadrant rule fails on 79.9% of objects. The edge-based rule never produces a twisted quad, but ~42% of objects are inherently ambiguous: nearly flat top edge, near-duplicate corners, or corners on the image border.
- Common settings: `efficientnet_b0`, SoftDelta depth loss, L1 + CIoU bbox loss, 50 epochs, batch 32, AdamW + OneCycle (lr 3e-4), single seed 42.
- Evaluation is on the test split. Depth is **always** compared to GT sensor depth (valid pixels, 0.5–20 m).

### 4. Results (test split)

**Depth vs GT sensor**

| Model | δ1 ↑ | AbsRel ↓ | RMSE (m) ↓ | 0–5 m δ1 ↑ | Holes predicted < 2 m ↓ |
|---|---|---|---|---|---|
| gt_raw | **0.770** | 0.215 | 2.79 | **0.846** | 33.5% |
| gt_canonical | **0.770** | 0.211 | 2.78 | 0.843 | 33.8% |
| pseudo_raw | 0.704 | 0.260 | 2.26 | 0.711 | **0.0%** |
| pseudo_canonical | 0.706 | 0.264 | 2.27 | 0.706 | **0.0%** |
| *Teacher (pseudo label itself)* | 0.766 | 0.202 | 2.02 | 0.764 | – |

**Detection, keypoints, traffic light**

| Model | bbox IoU ↑ | kpt err (px) ↓ | PCK@10px ↑ | Light acc | Light bal-acc ↑ | Light macro-F1 ↑ |
|---|---|---|---|---|---|---|
| gt_raw | 0.483 | 41.8 | 0.187 | 0.958 | 0.771 | 0.832 |
| gt_canonical | 0.485 | 40.8 | 0.207 | 0.962 | 0.766 | 0.839 |
| pseudo_raw | 0.564 | 39.3 | 0.263 | **0.968** | **0.818** | **0.880** |
| pseudo_canonical | **0.596** | **35.2** | **0.320** | 0.964 | 0.794 | 0.862 |

Keypoint error is measured after canonicalizing both prediction and GT, so raw and canonical runs are compared fairly. Light test support: No-Light 868, Green 39, Red 65.

Full tables (per zone, per corner, per-class P/R/F1, confusion matrices) are in [`results_v3_en.md`](results_v3_en.md).

### 5. Key findings
1. **Pseudo-trained students copy the teacher, including its errors.** Even with oracle per-frame calibration, the teacher reaches only δ1 0.766. Pseudo students stay below it (~0.705), and their error maps reproduce the teacher's error regions. For example, on the white-car frame the teacher scores δ1 0.62, the pseudo students 0.59–0.67, and the GT students 0.91.
2. **The teacher is weakest at close range (0–5 m).** This is the most important range for pedestrians: GT models reach δ1 0.85 there, pseudo models ~0.71.
3. **GT-trained models fail in sensor holes.** On pixels where the sensor gives no depth (sky, far objects, glossy surfaces), they predict < 2 m on ~34% of pixels. Pseudo models predict 0% there. The two supervision sources have **complementary** weaknesses.
4. **Pseudo depth helps the other heads.** bbox IoU rises from 0.48 to 0.56–0.60, and light balanced accuracy from 0.77 to 0.79–0.82. A plausible reason is denser, smoother depth supervision giving better shared features.
5. **Canonical corner order helps when paired with pseudo depth.** Keypoint error drops from 39.3 to 35.2 px and PCK@10 rises from 0.26 to 0.32, with no keypoint collapse (spread ≈ 1.0). With GT depth the gain is small.
6. **Traffic light:** errors are mostly missed lights predicted as No-Light, not Green↔Red swaps. Red recall (60–66%) is the weakest. Data is limited, and with 39 Green test frames one frame equals 2.6 points.
7. **Detection** works well on near crossings. It misses far or small crossings at the image border and sometimes merges two adjacent crossings into one box.

### 6. Figures

| Depth predictions | Error maps (AbsRel vs GT) |
|---|---|
| ![depth](fig_v3_en_depth.png) | ![error](fig_v3_en_error.png) |

| Detection (GT white dashed, prediction colored) | Traffic light F1 + confusion matrices |
|---|---|
| ![detection](fig_v3_en_detection.png) | ![light](fig_v3_en_light.png) |

### 7. Next steps
- **GT + pseudo (fill-only)**: GT depth on valid pixels, with the teacher filling only the sensor holes (`teacher_fill_only=True` in `train.py`). This targets findings 1–3 together.
- A permutation-invariant ("matched") keypoint loss for ambiguous corners.
- Traffic-light head: class weighting or label smoothing, no hue jitter, and a higher-resolution light branch.
- Multiple seeds to measure variance.

### 8. Reproduce
Environment: conda env `shimo_ml` (Python 3.10, torch 2.5.1, timm 1.0.19, transformers 4.56.1).
```bash
python prepare_v3.py        # extract zips -> ds_v3/, build dataset_v3.csv (session split)
python make_teacher_v3.py   # Depth-Anything-V2-Large pseudo labels + per-frame calibration
python train_v3.py          # train the 2x2 grid, test eval -> eval_results_v3.csv
python evaluate_v3.py       # re-evaluate all checkpoints/v3_*_last.pt
python report_v3_en.py      # English report + figures -> results_v3_en.md, fig_v3_en_*.png
```
The datasets (`ds_v3/`, zip files) and checkpoints are not stored in this repository.

---

## 日本語

### 1. 目的
スマートフォンカメラ画像（縦向き 512×256）から歩行者支援を行う、軽量なマルチタスクネットワーク（`model.py` の `MultiTaskNet`）です。Android への展開（ONNX → TFLite）を想定しています。1枚の画像から以下を推定します。

- **メトリック深度**（UNet デコーダ、0–20 m）
- **横断歩道のバウンディングボックスと objectness**（最大4スロット）
- 横断歩道ごとの **4隅のキーポイント**
- **信号状態**：No-Light / Green / Red
- **カメラ高さ**

### 2. データ（v3）
- Roboflow の COCO エクスポート（`Zebra Crossing Annotation Ver.2`）の 5,000 フレームです。各フレームに uint16（mm）のセンサ深度（`depth&imu data baru november 3`）が付いています。横断歩道オブジェクトは 3,600 個で、横断歩道のないフレームが 2,011 枚あります。カメラ高さは 120–160 cm です。
- 画像と深度の同期は `frame_id` で確認済みです。**IMU は使用していません。**
- 分割は **記録セッション単位**（seed 42）で、テストのセッションは学習に一切含まれません。

  | 分割 | フレーム数 | セッション数 |
  |---|---|---|
  | Train | 3,487 | 180 |
  | Val | 541 | 26 |
  | Test | 972 | 51 |

- 擬似深度：Depth-Anything-V2-Large（相対深度）の出力を、**フレームごとに**そのフレームの GT に2次多項式でキャリブレーションしたものです。キャリブレーションの平均 MAE は 1.28 m です。

### 3. 実験設計（2×2 グリッド）

| | キーポイント `raw`（アノテーション順） | キーポイント `canonical`（TL, TR, BL, BR） |
|---|---|---|
| **深度 `gt`**：センサ深度で学習（有効画素のみ） | `gt_raw` | `gt_canonical` |
| **深度 `pseudo`**：Depth-Anything 擬似ラベルで学習（全画素） | `pseudo_raw` | `pseudo_canonical` |

- **正規化した角の順序**（`kpt_order.py`）：
  1. 4点を重心まわりに時計回りに並べます。
  2. 平均 y が最小の隣接ペアを上辺とし、その左端を TL とします。
  3. 出力順は [TL, TR, BL, BR] です。

  元のアノテーションで TL/TR/BL/BR の順が一貫しているのは約70%だけです。よく使われる「bbox 中心による象限判定」は 79.9% のオブジェクトで失敗します。辺ベースの方法ではねじれた四角形は生じませんが、約42%のオブジェクトは本質的に曖昧です（上辺がほぼ水平、角がほぼ重複、または角が画像端にある）。
- 共通設定：`efficientnet_b0`、SoftDelta 深度損失、L1 + CIoU の bbox 損失、50 エポック、バッチ 32、AdamW + OneCycle（lr 3e-4）、seed 42 の1回のみ。
- 評価はテスト分割で行います。深度は**常に** GT センサ深度と比較します（有効画素、0.5–20 m）。

### 4. 結果（テスト分割）

**深度（GT センサとの比較）**

| モデル | δ1 ↑ | AbsRel ↓ | RMSE (m) ↓ | 0–5 m δ1 ↑ | 欠損部で 2 m 未満と予測 ↓ |
|---|---|---|---|---|---|
| gt_raw | **0.770** | 0.215 | 2.79 | **0.846** | 33.5% |
| gt_canonical | **0.770** | 0.211 | 2.78 | 0.843 | 33.8% |
| pseudo_raw | 0.704 | 0.260 | 2.26 | 0.711 | **0.0%** |
| pseudo_canonical | 0.706 | 0.264 | 2.27 | 0.706 | **0.0%** |
| *教師（擬似ラベルそのもの）* | 0.766 | 0.202 | 2.02 | 0.764 | – |

**検出・キーポイント・信号**

| モデル | bbox IoU ↑ | キーポイント誤差 (px) ↓ | PCK@10px ↑ | 信号 正解率 | 信号 バランス正解率 ↑ | 信号 macro-F1 ↑ |
|---|---|---|---|---|---|---|
| gt_raw | 0.483 | 41.8 | 0.187 | 0.958 | 0.771 | 0.832 |
| gt_canonical | 0.485 | 40.8 | 0.207 | 0.962 | 0.766 | 0.839 |
| pseudo_raw | 0.564 | 39.3 | 0.263 | **0.968** | **0.818** | **0.880** |
| pseudo_canonical | **0.596** | **35.2** | **0.320** | 0.964 | 0.794 | 0.862 |

キーポイント誤差は、予測と GT の両方を正規化順に並べ替えてから測っています。そのため raw と canonical を公平に比較できます。信号のテスト件数は No-Light 868、Green 39、Red 65 です。

全ての表（距離帯別、角ごと、クラス別 P/R/F1、混同行列）は [`results_v3_en.md`](results_v3_en.md) にあります。

### 5. 主な知見
1. **擬似ラベルで学習したモデルは、誤りも含めて教師をそのまま模倣します。** フレームごとの理想的なキャリブレーションを使っても、教師の δ1 は 0.766 にとどまります。擬似ラベルで学習したモデルはそれを下回り（約 0.705）、誤差マップも教師と同じ領域で誤っています。たとえば白い車のフレームでは、教師が δ1 0.62、pseudo モデルが 0.59–0.67、GT モデルが 0.91 です。
2. **教師は近距離（0–5 m）が最も弱いです。** 歩行者にとって最も重要な範囲で、GT モデルは δ1 0.85、pseudo モデルは約 0.71 です。
3. **GT で学習したモデルはセンサの欠損部で破綻します。** センサが深度を返さない画素（空、遠方物体、光沢面）の約34%で 2 m 未満と予測します。pseudo モデルではこれが 0% です。2つの教師信号は**相補的な**弱点を持っています。
4. **擬似深度は他のヘッドの性能を向上させます。** bbox IoU は 0.48 から 0.56–0.60 に、信号のバランス正解率は 0.77 から 0.79–0.82 に上がります。密で滑らかな深度教師信号によって、共有特徴が良くなったためと考えられます。
5. **正規化した角の順序は、擬似深度と組み合わせたときに有効です。** キーポイント誤差は 39.3 から 35.2 px に下がり、PCK@10 は 0.26 から 0.32 に上がります。キーポイントの崩壊もありません（spread ≈ 1.0）。GT 深度との組み合わせでは改善は小さいです。
6. **信号：** 誤りの多くは信号の見逃し（No-Light と予測）で、Green と Red の取り違えではありません。Red の再現率（60–66%）が最も低いです。データ量が少なく、テストの Green は 39 枚しかないため、1枚で 2.6 ポイント変わります。
7. **検出**は近くの横断歩道ではうまく機能します。画像端にある遠方や小さな横断歩道は見逃しやすく、隣接する2つの横断歩道を1つの箱にまとめてしまうこともあります。

### 6. 図

| 深度予測 | 誤差マップ（GT に対する AbsRel） |
|---|---|
| ![depth](fig_v3_en_depth.png) | ![error](fig_v3_en_error.png) |

| 検出（GT：白破線、予測：色付き） | 信号の F1 と混同行列 |
|---|---|
| ![detection](fig_v3_en_detection.png) | ![light](fig_v3_en_light.png) |

### 7. 今後の課題
- **GT + 擬似ラベル（欠損補完のみ）**：有効画素では GT 深度を使い、教師はセンサ欠損部だけを補完します（`train.py` の `teacher_fill_only=True`）。知見 1–3 にまとめて対処できます。
- 曖昧な角に対応する、並べ替え不変（matched）のキーポイント損失。
- 信号ヘッドの改善：クラス重み付けや label smoothing、色相ジッタの除去、高解像度の信号ブランチ。
- 複数シードによる分散の評価。

### 8. 再現手順
環境：conda env `shimo_ml`（Python 3.10、torch 2.5.1、timm 1.0.19、transformers 4.56.1）。
```bash
python prepare_v3.py        # zip を ds_v3/ に展開し、dataset_v3.csv を作成（セッション単位で分割）
python make_teacher_v3.py   # Depth-Anything-V2-Large 擬似ラベル + フレームごとのキャリブレーション
python train_v3.py          # 2x2 グリッドを学習し、テスト評価 -> eval_results_v3.csv
python evaluate_v3.py       # checkpoints/v3_*_last.pt を全て再評価
python report_v3_en.py      # 英語レポートと図 -> results_v3_en.md, fig_v3_en_*.png
```
データセット（`ds_v3/` と zip ファイル）とチェックポイントはこのリポジトリには含めていません。

</details>

## TFLite変換 / TFLite export

FP32・FP16の変換手順は [TFLite変換](TFLITE_EXPORT.md) を参照してください。
See [TFLite export](TFLITE_EXPORT.md) for FP32 and FP16 conversion.
