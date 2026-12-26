# 信号位置の補助学習 / Signal-location auxiliary training

## 日本語

### 目的

自前データだけで信号位置を補助学習すると、信号状態の識別が改善するか、[main-only基準](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1)と比較する。GuideCaneODの画像は使用しない。

### 方法

元の信号3クラス・4点・物体有無・深度の出力と損失を維持し、学習用に信号の矩形を予測する補助ヘッドとSmooth L1損失を追加する。補助損失の重みは0.5。信号矩形の教師は自前finalの**trainだけ**から取り、valid/testの信号位置は学習に使用しない。bboxは歩行者用信号の位置を示し、旧モデルの横断歩道bboxとは異なる。推論時に補助ヘッドを取り除く変換は未実装なので、現段階のモデルにはこの小さなヘッドも含まれる。

共通条件：final train 3,727枚・valid 528枚・test 1,074枚、100エポック、seed 42/43/44、FP32、batch 32。同じ検証スコアで重みを選び、テストセットは選定に使わない。GT/pseudo × raw/canonicalの4条件を指定可能。他の実験用変更は設定上無効。

### アノテーションと実行

既存のfinalには信号位置の正解矩形がない。次のコマンドでtrain内のRed/Green 432枚の記入用CSVを共有データに生成した。現時点で矩形欄は空白。対象の歩行者用信号を目視で確認し、正規化した中心x・中心y・幅w・高さhを記入し、確認済みの行だけapproved=1にする。完成版は共有データの annotations/final/signal_boxes_train.csv として保存する。No-Lightの画像やGuideCaneODの画像を信号位置教師として自動流用しない。

```powershell
.\START_CONTROLLED_EXPERIMENT.cmd --make-template
.\START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw
.\START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw pseudo/raw
.\START_CONTROLLED_EXPERIMENT.cmd
```

テンプレートは共有データの annotations/final/signal_boxes_train_template.csv。学習結果はこの作業フォルダの .local/signal_location_aux_v1/ に保存する。学習開始はユーザーの手動操作。正解矩形が無い間は、事前確認と学習は明確なエラーで停止する。

### 結果

学習前の構造確認では、main-onlyからのモデル全体のパラメータ数は5,704,228 → 5,705,256（+1,028）。

未学習。432枚分のアノテーション用テンプレート、コード、単体テストまで完成した。信号位置の正解ラベルがまだないため、性能は未測定。

### 考察

信号位置を教えると小さな信号に注意が向く可能性があるが、背景や別の信号への過適合も起こり得る。クラス別precision・recall・F1と、Red/No-Light→Greenの誤りをmain-onlyと比較する。位置教師が一部の画像だけなら、その件数と選択の偏りも報告する。

## English

### Purpose

Test whether signal-location auxiliary supervision on the original final data improves signal classification against the saved main-only control. No GuideCaneOD images are used.

### Method

Keep the original three-class signal, four-point, objectness, and dense-depth outputs and losses. Add a pedestrian-signal box head with 0.5-weight Smooth L1 loss. Only reviewed boxes on the original train split may supervise the head. This box denotes the signal, not the previously studied crosswalk box. The auxiliary head remains in the current model; removing it for inference has not been implemented. Fixed final split: 3,727 train, 528 validation, 1,074 test; 100 epochs, seeds 42/43/44, FP32, batch 32 and the same validation checkpoint rule. All four GT/pseudo × raw/canonical conditions are selectable.

### Annotation and run

The original final annotations have no signal boxes. A worksheet for the 432 Red/Green training images has been created at annotations/final/signal_boxes_train_template.csv under shared data. Review the target signal, enter normalized center x/y and width/height, mark approved rows with 1, and save as annotations/final/signal_boxes_train.csv. Run START_CONTROLLED_EXPERIMENT.cmd --verify --condition gt/raw to check the completed labels, then START_CONTROLLED_EXPERIMENT.cmd --condition gt/raw to train. Multiple conditions are accepted; no arguments selects all four. Training is started manually. Outputs go to .local/signal_location_aux_v1/.

### Results

Before training, parameter counts were measured: 5,704,228 to 5,705,256 parameters (+1,028).

Training has not started. The 432-row template, implementation and unit checks are complete. Accuracy is unmeasured because the location labels have not been supplied.

### Discussion

Location supervision might improve attention to small signals, but could overfit to backgrounds or a different signal. Compare per-class precision, recall and F1 and false-Green counts with main-only. Report the number and selection of reviewed boxes.
