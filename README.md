# 2026-12-28-signal-imvisible-mixing-hard-negative-v1

## 日本語

### 目的

外部信号画像の混合と自前の危険な誤判定への重点学習を両立できるか検証する。

### 方法

自前画像32枚と、目視済みImVisible訓練画像16枚（No-Light 8・Red 4・Green 4）を同じエンコーダー通過バッチに入れる。外部画像には信号損失のみを重み0.5で与える。同時に、自前Red・No-Lightの難例上位25%へ重み0.5の追加損失を与える。

対照は `2026-12-01-auxiliary-task-ablation-v1` の `main-only` の**同じ条件**です。bbox・高さは出力せず、`final` の分割、自前画像32枚/更新、EfficientNet-B0、SoftDelta、FP32、100エポック、seed 42/43/44、検証セットでの重み選定、選定後のテスト評価を揃えます。GT/pseudo × raw/canonicalを選べます。変更はこのブランチの `imvisible-mixing-hard-negative` だけです。

### 実行方法

このブランチの作業フォルダを開き、次を実行します。`--verify` は学習を始めません。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定できます。引数なしでは4条件すべてを順番に実行します。結果は `.local/signal_imvisible_mixing_hard_negative_v1/imvisible-mixing-hard-negative/<条件>/` に保存されます。1条件につき各seed 100エポックです。

### 結果
GT/raw のみ実施。3 seed × 100エポック完了、検証セットで選択したエポック（42/43/44）は 91/61/78。固定test 1,074枚（No-Light 951、Green 42、Red 81）で評価。選定重みSHA256とmain-onlyの対応を照合済み。他条件は未実施。誤判定件数はseed間の予測の合計であり、ユニーク画像数ではない。

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.3953 | 14.1850 → 15.2908 | 13.8100 → 12.7199 | 13.5340 → 13.8020 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7420 | 0.7519 → 0.7510 | 0.7471 → 0.7307 | 0.7453 → 0.7412 |
| Macro F1 | 0.9039 → 0.9359 | 0.9025 → 0.9119 | 0.9107 → 0.9116 | 0.9057 → 0.9198 |
| No-Light precision | 0.9833 → 0.9864 | 0.9783 → 0.9793 | 0.9783 → 0.9813 | 0.9800 → 0.9823 |
| No-Light recall | 0.9916 → 0.9926 | 0.9968 → 0.9958 | 0.9968 → 0.9926 | 0.9951 → 0.9937 |
| No-Light f1 | 0.9874 → 0.9895 | 0.9875 → 0.9875 | 0.9875 → 0.9869 | 0.9875 → 0.9880 |
| Green precision | 0.9000 → 0.9730 | 0.9375 → 0.9688 | 0.9429 → 0.9412 | 0.9268 → 0.9610 |
| Green recall | 0.8571 → 0.8571 | 0.7143 → 0.7381 | 0.7857 → 0.7619 | 0.7857 → 0.7857 |
| Green f1 | 0.8780 → 0.9114 | 0.8108 → 0.8378 | 0.8571 → 0.8421 | 0.8487 → 0.8638 |
| Red precision | 0.8800 → 0.9125 | 0.9589 → 0.9467 | 0.9571 → 0.9231 | 0.9320 → 0.9274 |
| Red recall | 0.8148 → 0.9012 | 0.8642 → 0.8765 | 0.8272 → 0.8889 | 0.8354 → 0.8889 |
| Red f1 | 0.8462 → 0.9068 | 0.9091 → 0.9103 | 0.8874 → 0.9057 | 0.8809 → 0.9076 |
| Red → Green | 1 → 0 | 1 → 0 | 1 → 1 | 1.00 → 0.33 |
| No-Light → Green | 3 → 1 | 1 → 1 | 1 → 1 | 1.67 → 1.00 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.8020 | 13.8020 | 13.8031 |
| 2–5 m depth RMSE (m) | 0.7412 | 0.7412 | 0.7413 |
| Macro F1 | 0.9198 | 0.9198 | 0.9198 |
| No-Light precision | 0.9823 | 0.9823 | 0.9823 |
| No-Light recall | 0.9937 | 0.9937 | 0.9937 |
| No-Light f1 | 0.9880 | 0.9880 | 0.9880 |
| Green precision | 0.9610 | 0.9610 | 0.9610 |
| Green recall | 0.7857 | 0.7857 | 0.7857 |
| Green f1 | 0.8638 | 0.8638 | 0.8638 |
| Red precision | 0.9274 | 0.9274 | 0.9274 |
| Red recall | 0.8889 | 0.8889 | 0.8889 |
| Red f1 | 0.9076 | 0.9076 | 0.9076 |
| Red → Green | 0.3333 | 0.3333 | 0.3333 |
| No-Light → Green | 1.0000 | 1.0000 | 1.0000 |
| Red → Green (sum) | 1 | 1 | 1 |
| No-Light → Green (sum) | 3 | 3 | 3 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001095 | 0.154378 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

#### 単独手法との比較と外部固定test

保存済みの単独手法と対応するGT/raw条件を比較した（利用可能な場合）。探索的な比較である。外部ImVisibleの固定test（1,044枚：No-Light 420、Green 380、Red 244）は自前testと分離し、検証セットによる重み選定後にのみ評価した。外部参照CSVは選定重みの既存PyTorch集計・混同行列から再計算して作成したもので、再学習はしていない。mean行の誤検出件数は3 seed合計。

| GT/raw model | Macro F1 | Angle MAE (deg) | 2-5m RMSE (m) | Green P/R/F1 | Red->Green | NL->Green |
|---|---:|---:|---:|---:|---:|---:|
| main-only | 0.9057 | 13.5340 | 0.7453 | 0.9268/0.7857/0.8487 | 3 | 5 |
| imvisible_mixing_only (archived V3) | 0.9151 | 13.6030 | 0.7340 | 0.9386/0.8254/0.8770 | 1 | 6 |
| hard_negative_only | 0.9143 | 13.8987 | 0.7337 | 0.9518/0.7540/0.8399 | 1 | 4 |
| Combined | 0.9198 | 13.8020 | 0.7412 | 0.9610/0.7857/0.8638 | 1 | 3 |

| Runtime / seed | Macro F1 | Accuracy | NL P/R/F1 | Green P/R/F1 | Red P/R/F1 | Red->Green | NL->Green |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch / 42 | 0.8965 | 0.8975 | 0.8584/0.8952/0.8765 | 0.9559/0.9132/0.9341 | 0.8807/0.8770/0.8789 | 1 | 15 |
| PyTorch / 43 | 0.9057 | 0.9061 | 0.8954/0.8762/0.8857 | 0.9251/0.9421/0.9335 | 0.8943/0.9016/0.8980 | 2 | 27 |
| PyTorch / 44 | 0.8987 | 0.9013 | 0.8552/0.9143/0.8838 | 0.9539/0.9263/0.9399 | 0.9071/0.8402/0.8723 | 2 | 15 |
| PyTorch / mean | 0.9003 | 0.9017 | 0.8697/0.8952/0.8820 | 0.9450/0.9272/0.9358 | 0.8940/0.8730/0.8830 | 5 (sum) | 57 (sum) |
| FP32 / 42 | 0.8965 | 0.8975 | 0.8584/0.8952/0.8765 | 0.9559/0.9132/0.9341 | 0.8807/0.8770/0.8789 | 1 | 15 |
| FP32 / 43 | 0.9057 | 0.9061 | 0.8954/0.8762/0.8857 | 0.9251/0.9421/0.9335 | 0.8943/0.9016/0.8980 | 2 | 27 |
| FP32 / 44 | 0.8987 | 0.9013 | 0.8552/0.9143/0.8838 | 0.9539/0.9263/0.9399 | 0.9071/0.8402/0.8723 | 2 | 15 |
| FP32 / mean | 0.9003 | 0.9017 | 0.8697/0.8952/0.8820 | 0.9450/0.9272/0.9358 | 0.8940/0.8730/0.8830 | 5 (sum) | 57 (sum) |
| FP16 / 42 | 0.8965 | 0.8975 | 0.8584/0.8952/0.8765 | 0.9559/0.9132/0.9341 | 0.8807/0.8770/0.8789 | 1 | 15 |
| FP16 / 43 | 0.9057 | 0.9061 | 0.8954/0.8762/0.8857 | 0.9251/0.9421/0.9335 | 0.8943/0.9016/0.8980 | 2 | 27 |
| FP16 / 44 | 0.8987 | 0.9013 | 0.8552/0.9143/0.8838 | 0.9539/0.9263/0.9399 | 0.9071/0.8402/0.8723 | 2 | 15 |
| FP16 / mean | 0.9003 | 0.9017 | 0.8697/0.8952/0.8820 | 0.9450/0.9272/0.9358 | 0.8940/0.8730/0.8830 | 5 (sum) | 57 (sum) |

### 考察
Macro F1 0.9057 → 0.9198; angle MAE 13.5340 → 13.8020°; 2–5 m RMSE 0.7453 → 0.7412 m; Green precision 0.9268 → 0.9610, recall 0.7857 → 0.7857; Red→Green 3→1, No-Light→Green 5→3 (total 8→4). 信号F1は改善、誤Green総数は減少。固定testの比較は探索的な結果であり実環境の誘導安全性を保証しない。TFLiteはPC上のCPU評価でありスマートフォンの速度は未測定。

実行経緯：12月29日15:11にユーザーのPC再起動でseed 42が中断した。保存済み64エポックのモデル、optimizer、scheduler、RNG、履歴とCSVを検証し、epoch_064.ptとの全モデルテンソル一致を確認した上で65エポック目から再開した。再実行した学習・評価は18:17:46にexit 0、変換・評価は18:23:31にexit 0。学習条件は変更していない。

自前固定testでは、main-onlyからMacro F1が0.9057→0.9198、Green precisionが0.9268→0.9610、Green recallは0.7857で維持、Red→GreenとNo-Light→Green合計は8→4に減少した。角度MAEは13.534→13.802°と悪化し、深度RMSEは0.7453→0.7412 mとわずかに改善した。Hard Negative単独に対してF1・Green recall・角度が改善する一方、深度は悪化した。アーカイブのMixing単独V3に対してはF1とGreen precisionが向上したがGreen recall、角度、深度は悪化した。V3はRed/Greenを各8枚サンプリングして各4枚を残し、No-Lightに別RNGを使うのに対し、本実験は8/4/4枚を単一RNGで直接サンプリングするため、同じseedでも同一バッチ列ではなく、純粋なHard Negative追加のアブレーションではない。

外部ImVisible固定testにおけるアーカイブのmain-onlyはMacro F1 0.5419、Green P/R 0.8973/0.2675、誤Green 1+34=35、Mixing単独V3は0.9012、0.9602/0.9325、3+41=44。本実験は0.9003、0.9450/0.9272、5+57=62であり、V3に対して誤Greenは増加した。自前testでの改善が外部testで再現したとはいえない。アーカイブは同じ外部manifest・選定重み・固定testの保存済み結果を照合したもので新規学習・再評価ではない。自前testのGreenは42ユニーク画像のみであり、3 seed合計は独立画像数ではない。外部testを重み選定に使用していない。

## English

### Purpose

Test external signal supervision together with extra focus on unsafe mistakes in final images.

### Method

Pass 32 final images and 16 reviewed ImVisible train images (8 No-Light, 4 Red, 4 Green) through one encoder batch. Apply only signal loss to external images at weight 0.5, and add weight 0.5 to the hardest 25% final Red/No-Light examples.

The control is the **same-condition** `main-only` result on `2026-12-01-auxiliary-task-ablation-v1`. Both omit bbox and height. The final split, 32 final images per update, EfficientNet-B0, SoftDelta, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test isolation stay fixed. GT/pseudo × raw/canonical are selectable. Only `imvisible-mixing-hard-negative` is enabled here.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions may be passed together. With no arguments, all four conditions run in sequence. Outputs are in `.local/signal_imvisible_mixing_hard_negative_v1/imvisible-mixing-hard-negative/<condition>/`. Each seed runs 100 epochs per condition.

### Results
GT/raw only: all 3 × 100 main epochs verified, selected epochs (42/43/44) 91/61/78; validation-only selection, fixed test 1,074 images (No-Light 951, Green 42, Red 81). Checkpoint SHA256 and matched main-only protocol verified. Other conditions were not run. Counts sum predictions over seeds, not unique images.

| Metric (main-only → experiment) | seed 42 | seed 43 | seed 44 | 3-seed mean |
|---|---:|---:|---:|---:|
| 2-point angle MAE (deg) | 12.6068 → 13.3953 | 14.1850 → 15.2908 | 13.8100 → 12.7199 | 13.5340 → 13.8020 |
| 2–5 m depth RMSE (m) | 0.7370 → 0.7420 | 0.7519 → 0.7510 | 0.7471 → 0.7307 | 0.7453 → 0.7412 |
| Macro F1 | 0.9039 → 0.9359 | 0.9025 → 0.9119 | 0.9107 → 0.9116 | 0.9057 → 0.9198 |
| No-Light precision | 0.9833 → 0.9864 | 0.9783 → 0.9793 | 0.9783 → 0.9813 | 0.9800 → 0.9823 |
| No-Light recall | 0.9916 → 0.9926 | 0.9968 → 0.9958 | 0.9968 → 0.9926 | 0.9951 → 0.9937 |
| No-Light f1 | 0.9874 → 0.9895 | 0.9875 → 0.9875 | 0.9875 → 0.9869 | 0.9875 → 0.9880 |
| Green precision | 0.9000 → 0.9730 | 0.9375 → 0.9688 | 0.9429 → 0.9412 | 0.9268 → 0.9610 |
| Green recall | 0.8571 → 0.8571 | 0.7143 → 0.7381 | 0.7857 → 0.7619 | 0.7857 → 0.7857 |
| Green f1 | 0.8780 → 0.9114 | 0.8108 → 0.8378 | 0.8571 → 0.8421 | 0.8487 → 0.8638 |
| Red precision | 0.8800 → 0.9125 | 0.9589 → 0.9467 | 0.9571 → 0.9231 | 0.9320 → 0.9274 |
| Red recall | 0.8148 → 0.9012 | 0.8642 → 0.8765 | 0.8272 → 0.8889 | 0.8354 → 0.8889 |
| Red f1 | 0.8462 → 0.9068 | 0.9091 → 0.9103 | 0.8874 → 0.9057 | 0.8809 → 0.9076 |
| Red → Green | 1 → 0 | 1 → 0 | 1 → 1 | 1.00 → 0.33 |
| No-Light → Green | 3 → 1 | 1 → 1 | 1 → 1 | 1.67 → 1.00 |

| Metric (3-seed mean) | PyTorch | FP32 TFLite | FP16 TFLite |
|---|---:|---:|---:|
| 2-point angle MAE (deg) | 13.8020 | 13.8020 | 13.8031 |
| 2–5 m depth RMSE (m) | 0.7412 | 0.7412 | 0.7413 |
| Macro F1 | 0.9198 | 0.9198 | 0.9198 |
| No-Light precision | 0.9823 | 0.9823 | 0.9823 |
| No-Light recall | 0.9937 | 0.9937 | 0.9937 |
| No-Light f1 | 0.9880 | 0.9880 | 0.9880 |
| Green precision | 0.9610 | 0.9610 | 0.9610 |
| Green recall | 0.7857 | 0.7857 | 0.7857 |
| Green f1 | 0.8638 | 0.8638 | 0.8638 |
| Red precision | 0.9274 | 0.9274 | 0.9274 |
| Red recall | 0.8889 | 0.8889 | 0.8889 |
| Red f1 | 0.9076 | 0.9076 | 0.9076 |
| Red → Green | 0.3333 | 0.3333 | 0.3333 |
| No-Light → Green | 1.0000 | 1.0000 | 1.0000 |
| Red → Green (sum) | 1 | 1 | 1 |
| No-Light → Green (sum) | 3 | 3 | 3 |
| Max image depth p99 abs difference vs PyTorch (m) | — | 0.001095 | 0.154378 |
| Depth parity tolerance exceeded (seeds) | — | 0/3 | 3/3 |
| Mean model size (MB, decimal) | — | 22.83 | 11.48 |

#### Component comparison and external held-out test

Saved component results are compared under matched original GT/raw evaluation conditions; mixing-only V3 is archival, with a different sampler. Comparisons are exploratory. The external ImVisible test (1,044 images: No-Light 420, Green 380, Red 244) is separate from the original fixed test and was evaluated only after validation-based weight selection. The external reference CSV was derived from the validated PyTorch summary/confusion matrices for the selected checkpoints; it does not involve new training. Counts in mean rows are totals across seeds.

| GT/raw model | Macro F1 | Angle MAE (deg) | 2-5m RMSE (m) | Green P/R/F1 | Red->Green | NL->Green |
|---|---:|---:|---:|---:|---:|---:|
| main-only | 0.9057 | 13.5340 | 0.7453 | 0.9268/0.7857/0.8487 | 3 | 5 |
| imvisible_mixing_only (archived V3) | 0.9151 | 13.6030 | 0.7340 | 0.9386/0.8254/0.8770 | 1 | 6 |
| hard_negative_only | 0.9143 | 13.8987 | 0.7337 | 0.9518/0.7540/0.8399 | 1 | 4 |
| Combined | 0.9198 | 13.8020 | 0.7412 | 0.9610/0.7857/0.8638 | 1 | 3 |

| Runtime / seed | Macro F1 | Accuracy | NL P/R/F1 | Green P/R/F1 | Red P/R/F1 | Red->Green | NL->Green |
|---|---:|---:|---:|---:|---:|---:|---:|
| PyTorch / 42 | 0.8965 | 0.8975 | 0.8584/0.8952/0.8765 | 0.9559/0.9132/0.9341 | 0.8807/0.8770/0.8789 | 1 | 15 |
| PyTorch / 43 | 0.9057 | 0.9061 | 0.8954/0.8762/0.8857 | 0.9251/0.9421/0.9335 | 0.8943/0.9016/0.8980 | 2 | 27 |
| PyTorch / 44 | 0.8987 | 0.9013 | 0.8552/0.9143/0.8838 | 0.9539/0.9263/0.9399 | 0.9071/0.8402/0.8723 | 2 | 15 |
| PyTorch / mean | 0.9003 | 0.9017 | 0.8697/0.8952/0.8820 | 0.9450/0.9272/0.9358 | 0.8940/0.8730/0.8830 | 5 (sum) | 57 (sum) |
| FP32 / 42 | 0.8965 | 0.8975 | 0.8584/0.8952/0.8765 | 0.9559/0.9132/0.9341 | 0.8807/0.8770/0.8789 | 1 | 15 |
| FP32 / 43 | 0.9057 | 0.9061 | 0.8954/0.8762/0.8857 | 0.9251/0.9421/0.9335 | 0.8943/0.9016/0.8980 | 2 | 27 |
| FP32 / 44 | 0.8987 | 0.9013 | 0.8552/0.9143/0.8838 | 0.9539/0.9263/0.9399 | 0.9071/0.8402/0.8723 | 2 | 15 |
| FP32 / mean | 0.9003 | 0.9017 | 0.8697/0.8952/0.8820 | 0.9450/0.9272/0.9358 | 0.8940/0.8730/0.8830 | 5 (sum) | 57 (sum) |
| FP16 / 42 | 0.8965 | 0.8975 | 0.8584/0.8952/0.8765 | 0.9559/0.9132/0.9341 | 0.8807/0.8770/0.8789 | 1 | 15 |
| FP16 / 43 | 0.9057 | 0.9061 | 0.8954/0.8762/0.8857 | 0.9251/0.9421/0.9335 | 0.8943/0.9016/0.8980 | 2 | 27 |
| FP16 / 44 | 0.8987 | 0.9013 | 0.8552/0.9143/0.8838 | 0.9539/0.9263/0.9399 | 0.9071/0.8402/0.8723 | 2 | 15 |
| FP16 / mean | 0.9003 | 0.9017 | 0.8697/0.8952/0.8820 | 0.9450/0.9272/0.9358 | 0.8940/0.8730/0.8830 | 5 (sum) | 57 (sum) |

### Discussion
Macro F1 0.9057 → 0.9198; angle MAE 13.5340 → 13.8020°; 2–5 m RMSE 0.7453 → 0.7412 m; Green precision 0.9268 → 0.9610, recall 0.7857 → 0.7857; Red→Green 3→1, No-Light→Green 5→3 (total 8→4). Macro F1 improved, angle MAE worsened, depth improved. False-Green total improved; this fixed test comparison is exploratory and does not establish real-world guidance safety. TFLite CPU desktop evaluation only; phone performance unmeasured.

Execution issues: The user's PC reboot interrupted seed 42 at 15:11 on Dec 29. The saved 64 epochs, model/optimizer/scheduler/RNG/history and CSV were verified, including exact equality of all model tensors to epoch_064.pt. Training resumed at epoch 65 with unchanged conditions; training/evaluation returned exit 0 at 18:17:46, conversion/evaluation exit 0 at 18:23:31.

On the original fixed test, Macro F1 rose from 0.9057 to 0.9198, Green precision from 0.9268 to 0.9610, Green recall stayed at 0.7857, and total false Green fell from 8 to 4. Angle MAE worsened (13.534 to 13.802 degrees), while depth RMSE improved slightly (0.7453 to 0.7412 m). Compared with hard-negative only, F1, Green recall and angle improved, but depth worsened. Compared with archived mixing-only V3, F1 and Green precision improved but Green recall, angle and depth worsened. V3 sampled eight examples each of Red and Green and retained four of each, with a separate No-Light RNG; this run samples 8/4/4 directly with one RNG. Therefore the same seeds do not imply the same mini-batch stream, and this is not a clean hard-negative-only ablation.

On the separate held-out ImVisible test, the archived main-only achieved Macro F1 0.5419, Green P/R 0.8973/0.2675 and false Green 1+34=35; archived mixing-only V3 achieved 0.9012, 0.9602/0.9325 and 3+41=44. This run achieved 0.9003, 0.9450/0.9272 and 5+57=62: false Green increased relative to V3. The original test improvement did not replicate on the external test. Archived results were checked against the same external manifest, selected weights and saved test results, not newly trained or reevaluated. There are only 42 unique Green images in the original test; totals across three seeds are not independent image counts. The external test was not used for weight selection.
