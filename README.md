# 2026-12-29-signal-exposure-saturation-augmentation-v1

## 日本語

### 目的

日光などで信号機の色が薄く見える条件に対し、学習時の露出・彩度変動の効果を同条件のmain-onlyと比較する。

### 方法

露出と彩度の変化に対する耐性を検証する。補正は学習時のみ適用し、検証・テストは元画像を使用する。 256×512のRGB画像に補正を行う。深度、横断歩道アノテーション、信号ラベルは変更しない。bboxと高さは出力しない。モデル構造、finalの分割、batch 32、FP32、100エポック、seed 42/43/44、検証セットでの重み選定とテスト評価はmain-onlyに揃える。GT/pseudo × raw/canonicalを選べる。設定値は `color_processing.py` に記録する。

### 実行方法

対象ブランチのフォルダで実行する。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

`--condition gt/canonical pseudo/raw pseudo/canonical` のように複数指定可能。引数なしでは4条件すべてを順番に実行する。結果は `.local/signal_exposure_saturation_augmentation_v1/exposure-saturation/<条件>/` に保存する。

### 結果

本学習は未実行。入力検証と短いテストは通過した。学習後に各クラスのprecision・recall・F1、偽Green数、2中点角度MAE、2～5 m深度RMSEをmain-onlyと比較する。

### 考察

信号の改善と角度・深度の変化を併せて確認する。補正の効果は測定結果が出るまで判断しない。

## English

### Purpose

Compare Training-only exposure and saturation variation with the matching main-only control for signal colors washed out by bright scenes.

### Method

Randomize gamma (0.8 to 1.25) and saturation (0.7 to 1.3) on train images. Apply the variation only in training, leaving validation and test images unchanged. Processing keeps a 256×512 RGB input. Depth and annotation targets remain unchanged. The model omits bbox and height. The final split, batch 32, FP32, 100 epochs, seeds 42/43/44, validation checkpoint selection, and test evaluation match main-only. GT/pseudo × raw/canonical are selectable. Exact values are in `color_processing.py`.

### Run

From this branch checkout:

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
```

Multiple conditions can be specified together. No arguments run all four conditions. Outputs are in `.local/signal_exposure_saturation_augmentation_v1/exposure-saturation/<condition>/`.

### Results

Full training has not started. Input verification and short tests passed. After training, compare per-class precision, recall and F1, false Green counts, midpoint angle MAE, and 2–5 m depth RMSE against main-only.

### Discussion

Assess signal changes together with angle and depth. Any improvement remains unverified until training and evaluation finish.
