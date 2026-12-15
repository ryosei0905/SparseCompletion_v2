# 深度欠損マスク修正版の統合モデル V4 / Integrated model V4 with corrected depth masking

## 日本語 / Japanese

### 目的

欠損マスクを修正した条件でタスク別順位の候補を評価する。

### 方法

固定したfinal分割を使い、検証スコアでseedごとの重みを選んだ。対照との違いと起動オプションは下記の実験手順を参照。比較表では新規候補と、既存学習を再利用した構成を区別する。 起動ファイルは START_INTEGRATED.cmd。

### 結果

自前finalテスト1,074枚・seed 42/43/44の平均。保存済み条件は gt/raw。「—」は当該出力の値がない構成。

| 条件 / Condition | 構成 / Profile | 対照・学習 / Run origin | 2点角度 MAE (°) | 直接角度 MAE (°) | 2–5 m RMSE (m) | 信号 macro F1 | 全体 RMSE (m) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gt/raw | main-only-control | 対照 / Control | 10.081 | — | 0.7398 | 0.9389 | 1.7253 |
| gt/raw | 225dc4fbfc54de6f1c47 (imvisible-v2 / four-point-direct / near-2x) | 再利用 / Reused | 8.110 | 6.473 | 0.7331 | 0.9352 | 1.7205 |
| gt/raw | be08ed204bff53cf5c09 (imvisible-v1 / midpoint-direct / uniform) | 探索候補 / Search candidate | 8.741 | 6.691 | 0.7359 | 0.9332 | 1.6939 |
| gt/raw | 3498d9f58b24f939cd76 (none / grid-direct / entrance) | 探索候補 / Search candidate | 8.794 | 6.529 | 0.7483 | 0.9330 | 1.7295 |

### 考察

順位1はV3と同じ学習を再利用し、評価した統合候補中で主要3指標が最良。順位2・3は別の構成として記録した。

## English

### Objective

Test task-ranked integrated candidates with corrected depth masking.

### Method

Use the fixed final split and validation-score checkpoint selection by seed. The original protocol below documents the controlled changes and launch options. The table labels controls and reused runs. Launcher START_INTEGRATED.cmd.

### Results

The table above lists the verified three-seed means on the 1,074-image final test set for gt/raw.

### Discussion

Rank one reuses V3's training and led the integrated candidates on all three main metrics. Ranks two and three use distinct configurations.

## 保存済みTFLite評価 / Saved TFLite evaluation

FP16のGT/raw、3 seed平均。元テスト1,074枚とImVisible 1,044枚で評価した。共通順位1はv3とv4で同じ重みを使う。

| 構成 / Profile | FP16容量 (MiB) | 2点角度MAE (°) | 直接角度MAE (°) | 2–5 m RMSE (m) | 自前macro F1 | ImVisible macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 共通順位1 / Shared rank 1 | 10.96 | 8.108 | 6.473 | 0.7334 | 0.9352 | 0.9244 |
| 順位2 / Rank 2 | 11.00 | 8.797 | 6.530 | 0.7483 | 0.9330 | 0.5889 |
| 順位3 / Rank 3 | 10.95 | 8.735 | 6.695 | 0.7360 | 0.9348 | 0.6628 |

共通順位1のFP32は21.79 MiB、2点角度MAE 8.110°、2–5 m RMSE 0.7331 m、自前macro F1 0.9352。FP16では全体指標の差は小さい。変換確認画像でPyTorchとの局所的な深度差が最大1.58 m出ている。スマートフォン実測は評価記録に含まれていない。

The table reports three-seed FP16 GT/raw means. Rank one is shared between V3 and V4. Its FP32 file is 21.79 MiB, with 8.110° point-angle MAE, 0.7331 m near-depth RMSE, and 0.9352 in-house signal macro F1. The largest local depth deviation in the FP16 conversion checks was 1.58 m against PyTorch.

[全ブランチのTFLite評価 / All saved TFLite evaluations](https://github.com/ryosei0905/SparseCompletion_v2/blob/main/TFLITE_RESULTS.md)

## 学習手順と参照記録 / Training instructions and reference experiments

**基準②で候補を選ぶ。信号はmacro F1、角度は2点角度MAE、深度は2～5 m RMSEで順位付けした統合V2の候補を使用する。残りの5項目は総合スコアで順位付けする。**

## 実験設計

深度欠損マスクを修正したとき、旧統合モデルの性能がどう変わるかを比較する。センサ値の有限性と有効範囲をクリップの前に判定し、値0の欠損画素を深度損失から除外する。候補の順位は以前の個別実験で決めた順序のまま使う。

順位指定では、補助タスクはbboxあり・高さなし、画像拡張なし、EfficientNet-B0、標準深度デコーダー、自前画像の全タスクを初回から学習に固定する。

| 順位 | 信号 | 角度（V3・基準①） | 角度（V4・基準②） | 深度 |
|---|---|---|---|---|
| 1 | ImVisibleのRed 4・Green 4・No-Light 8 | 4点＋直接角度 | 4点＋直接角度 | 2～5 mの重み2倍 |
| 2 | 自前のみ | 2中点＋直接角度 | 格子4点＋直接角度 | 入口損失 |
| 3 | ImVisibleのRed 8・Green 8 | 格子4点＋直接角度 | 2中点＋直接角度 | 等重み |

データは同じfinal分割。種は42・43・44、各100エポック、FP32、TF32無効、自前バッチ32。採用重みは従来と同じ検証総合スコアで選ぶ。GT/rawの比較表には、マスク修正済みのbbox・高さなしmain-onlyの保存済み結果を対照として掲載する。対照の2点角度MAEは10.081°、2～5 m RMSEは0.740 m、信号macro F1は0.939（3 seed平均）。

## 実行手順 / Run

```powershell
.\START_INTEGRATED.cmd --verify
.\START_INTEGRATED.cmd
.\START_INTEGRATED.cmd --rank 2 3 --condition gt/raw
```

引数なしは共通1位のGT/rawだけを実行する。--rank 1 2 3で3構成を指定できる。--rankは以前の--task-rankでも指定できる。--top 2／--top 3で全組み合わせ、--planで学習せず候補と構成IDをCSVに出力、--configでIDから選択できる。ほかの教師条件は--conditionで選択できる。main-onlyの修正済み対照はGT/rawのみ。

同じ構成は主リポジトリの `.local/integrated_search_depth_mask/runs/<条件>/<構成ID>/` に保存し、V3とV4から共有する。中断後は同じコマンドで続行する。比較表は `.local/integrated_search_depth_mask/<total または task>/<ranks_1 など>/<条件>/comparison.csv` に更新される。マスク修正前の重みは旧結果として `.local/integrated_search/` にある。

## Protocol in English

V3 uses ranking policy 1, the aggregate three-task score for every factor. V4 uses policy 2, with signal macro F1, midpoint-derived angle MAE, and 2–5 m depth RMSE for the three task rankings, and the aggregate score for the other five factors. Both reuse the same corrected-mask run when their configurations match. The default launch runs only rank one under GT/raw. The completed corrected-mask main-only run is included as a GT/raw control. Checkpoint selection, data splits, and training settings stay matched to the earlier integration experiments.
