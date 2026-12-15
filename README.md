# 統合モデルの組み合わせ探索 V2 / Integrated model search V2

## 日本語 / Japanese

### 目的

信号・角度・深度を担当指標で順位付けして統合構成を比較する。

### 方法

固定したfinal分割を使い、検証スコアでseedごとの重みを選んだ。対照との違いと起動オプションは下記の実験手順を参照。比較表では新規候補と、既存学習を再利用した構成を区別する。 起動ファイルは START_INTEGRATED.cmd。

### 結果

自前finalテスト1,074枚・seed 42/43/44の平均。保存済み条件は gt/raw。「—」は当該出力の値がない構成。

| 条件 / Condition | 構成 / Profile | 対照・学習 / Run origin | 2点角度 MAE (°) | 直接角度 MAE (°) | 2–5 m RMSE (m) | 信号 macro F1 | 全体 RMSE (m) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| gt/raw | bff2d04da83bd7228a6b (imvisible-v2 / four-point-direct / near-2x) | 再利用 / Reused | 10.568 | 7.884 | 0.6520 | 0.9159 | 2.8417 |
| gt/raw | b9f6f284ff2ae6c061c5 (imvisible-v1 / midpoint-direct / uniform) | 探索候補 / Search candidate | 10.845 | 8.075 | 0.7429 | 0.9035 | 2.7595 |
| gt/raw | c45ac4469f8fb3f4098a (none / midpoint-direct / entrance) | 探索候補 / Search candidate | 10.886 | 8.298 | 0.7353 | 0.8868 | 2.8113 |
| gt/raw | 0c74447ac61a7cdab97c (none / grid-direct / entrance) | 探索候補 / Search candidate | 11.302 | 7.844 | 0.7351 | 0.8997 | 2.8091 |
| gt/raw | d21508ea0eae35a732a4 (imvisible-v1 / grid-direct / uniform) | 探索候補 / Search candidate | 11.493 | 8.153 | 0.7409 | 0.9082 | 2.7804 |
| gt/raw | 1d812e17f87e144aaf86 (none / midpoint-direct / uniform) | 再利用 / Reused | 12.720 | 8.946 | 0.7152 | 0.9016 | 2.8088 |
| gt/raw | d26874310cab8b3d1233 (none / four-point-direct / uniform) | 再利用 / Reused | 11.677 | 9.019 | 0.7369 | 0.8908 | 2.7507 |
| gt/raw | 95660be9498786c1044f (none / grid-direct / uniform) | 再利用 / Reused | 11.875 | 8.557 | 0.7573 | 0.8876 | 2.7629 |

### 考察

共通構成や幾何対照は再利用。追加候補b9f6f284…の2点角度MAEは10.845°だった。

## English

### Objective

Rank signal, angle and depth by their target-task metrics when choosing factor levels.

### Method

Use the fixed final split and validation-score checkpoint selection by seed. The original protocol below documents the controlled changes and launch options. The table labels controls and reused runs. Launcher START_INTEGRATED.cmd.

### Results

The table above lists the verified three-seed means on the 1,074-image final test set for gt/raw.

### Discussion

The common candidate and geometry controls are reused. Additional candidate b9f6f284… reached 10.845°.

## 学習手順と参照記録 / Training instructions and reference experiments

**② 信号・角度・深度は各タスクの指標で順位付け。**

Policy 2 ranks signal, angle, and depth by their own metrics.

[日本語](#比較設計) · [English](#search-design)

## 比較設計

各個別実験の保存済みGT/raw結果から各項目の上位2または3候補を取り、8項目の全組み合わせを学習する。V1は全項目を共通の3タスク総合スコアで順位付けする。V2は信号を信号macro F1、角度を2中点角度MAE、深度を2～5 m RMSEで順位付けし、残り5項目を共通スコアで順位付けする。候補表は、この設計時点での保存済み比較結果に固定する。

| 項目 | V1の上位順 | V2で変わる順位 |
|---|---|---|
| 補助タスク | bboxのみ → bbox＋高さ → 両方なし | 同じ |
| 画像拡張 | なし → 画質 → 画質＋左右反転 | 同じ |
| 信号学習 | ImVisible v2 → 外部なし → ImVisible v1 | 同じ |
| 横断歩道角度 | 4点＋直接角度 → 2中点＋直接角度 → 格子4点＋直接角度 | 4点＋直接角度 → 格子4点＋直接角度 → 2中点＋直接角度 |
| 深度 | 近距離2倍 → 入口損失 → 等重み | 同じ |
| エンコーダー | EfficientNet-B0 → MobileOne-S0 → EfficientNet-Lite0 | 同じ |
| デコーダー | 標準 → 軽量 | 同じ |
| 学習順 | 全タスクを初回から → 最初の5エポックは深度のみ | 同じ |

上位2では各256構成、共通128構成、合計384構成。上位3では同じ2,916構成になる。デコーダーと学習順はいずれも2候補。各構成は100エポック、seed 42・43・44、FP32、TF32無効、自前バッチ32。ImVisible v1/v2はどちらの学習順でも6エポック目から信号損失だけに使う。

同じ8項目・データ・学習条件は、V1／V2、上位2／上位3に共通する構成IDを持つ。保存済みの旧統合V3 GT/rawと、上位3に含まれる角度V2の独立した3構成は、設定・検証選定記録・重みのハッシュを照合して再利用する。旧統合V1・V2の個別記録は元の実験ディレクトリにある。

## 実行方法 / How to run

同じ起動ファイルが、現在の作業フォルダに対応する方式を実行する。既定値はGT/raw、上位2。 Only the selected strategy runs in each worktree. Defaults are GT/raw and top 2.

```powershell
.\START_INTEGRATED.cmd --top 2 --verify
.\START_INTEGRATED.cmd --top 3 --plan
.\START_INTEGRATED.cmd --top 2
.\START_INTEGRATED.cmd --top 3
```

--verifyで予定数と再利用数を表示する。--planで全候補とIDをCSVに出す。--config ID1 ID2を付けると、指定した構成から開始できる。条件は --condition gt/raw pseudo/raw のように指定する。--condition all は全4条件を指定する。上位2または上位3の全候補の学習を開始する前に、想定試行数を確認する。

共通保存先は主チェックアウトの .local/integrated_search/runs/<条件>/<構成ID>/。中断後は同じ指定で再実行する。方式別の .local/integrated_search/<total または task>/top_<2 または 3>/<条件>/ に、plan.csvとcomparison.csvを保存する。comparison.csvは完了に応じて更新し、検証スコア順で、テストの指標と重みの保存先を併記する。

旧統合V3の成果は .local/integrated_search/archives/integrated_multitask_v3/ にある。コードはGitタグ archive/integrated-multitask-v3 で確認できる。


### タスク別順位で2位・3位を比べる

V2の総合順位1位である「bboxのみ（高さなし）・画像拡張なし・EfficientNet-B0・標準深度デコーダー・初回から同時学習」を固定する。信号は自前テストのmacro F1、角度は2中点角度MAE、深度は2～5 mのRMSEで候補を選び、同じ順位の3候補を一つの構成にする。

| 指定 | 信号 | 角度 | 深度 |
|---|---|---|---|
| 1 | ImVisible v2 | 4点＋直接角度 | 近距離2倍 |
| 2 | 自前データのみ | 格子4点＋直接角度 | 入口損失 |
| 3 | ImVisible v1 | 2中点＋直接角度 | 等重み |

```powershell
.\START_INTEGRATED.cmd --task-rank 2 3 --condition gt/raw --verify
.\START_INTEGRATED.cmd --task-rank 2 3 --condition gt/raw
```

1を加えた指定では、GT/rawで旧統合V3の保存済み結果を比較に含める。指定した順位ごとに既存の構成IDを使うので、他の起動方法で完了済みの構成も再利用できる。結果は `.local/integrated_search/task/top_3/<条件>/comparison.csv` にまとまる。


## Search design

V1 ranks all eight factor levels by the shared three-task score. V2 ranks signal, angle, and depth by their task-specific test metrics and uses the shared score for the other factors. The shortlist is frozen from the completed GT/raw studies. Each launcher covers the complete Cartesian product for its chosen strategy and shortlist size. At top 2, each strategy has 256 configurations, with 128 shared. At top 3, the strategies share all 2,916 configurations.

The two strategies use the same shared run store and reuse exact matches, including the archived integrated V3 and eligible earlier angle studies. Use --verify to check counts, --plan to export the configuration IDs, or --config to run a subset. The same arguments resume an interrupted run. Every configuration uses 100 epochs, seeds 42/43/44, batch size 32, and FP32. Model selection uses the existing validation score. The comparative CSV also reports the three task metrics on the fixed test split.

With `--task-rank 2 3`, hold auxiliary tasks, augmentation, encoder, decoder, and training schedule at rank one and group signal, angle and depth candidates by their task-specific rank. Add rank `1` to include the archived V3 control for GT/raw. This mode uses the same checkpoint folders and top-three comparison CSV as running the equivalent configuration IDs explicitly.
