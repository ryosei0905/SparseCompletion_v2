# SparseCompletion_v2

[日本語](#日本語の学習記録) | [English](#training-summary-in-english)

## 日本語の学習記録

歩行者用信号の状態、横断歩道の角度、単眼深度を1つのモデルで推定する研究の実験一覧。移入元の再学習を基準に、補助タスク・拡張・外部データ・角度の教師を切り分けて検証した。学習は下記の各実験ブランチで実行した。

| 実験ブランチ | 学習で変更した内容 |
| --- | --- |
| [移入元V3の再学習](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | 移入元V3を `final` で再学習し、以降の共通基準を固定 |
| [bboxとカメラ高さの補助タスク検証](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | bboxとカメラ高さの有無を2×2で切り分け |
| [明るさ・コントラスト・左右反転の比較](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | 明るさ・コントラストと左右反転を比較 |
| [信号識別v1　ImVisibleの赤・青を追加](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1) | 目視済みの外部画像で赤・青の信号教師を追加 |
| [信号識別v2　ImVisibleの無点灯を追加](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2) | 外部16枚の内訳を赤4・青4・無点灯8枚に変更 |
| [4点座標を維持した角度学習](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v1) | 4点を維持し、中点座標・角度の補助損失を比較 |
| [2中点・直接角度を出力する学習](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v1) | 4点回帰を2中点・直接角度・両方の出力に置換 |

共通データは `final`（訓練3,727枚、検証528枚、テスト1,074枚）。各試行は100エポック、seed 42／43／44、FP32（TF32無効）、自前画像32枚／更新。検証では移入元GT/rawの100エポック目の3 seed平均を参照し、角度MAE・2〜5 m深度RMSE・信号macro F1の相対改善率の平均で重みを選んだ。各READMEに実行済み条件、評価結果と起動手順へのリンクがある。

[旧リポジトリの研究履歴](https://github.com/ryosei0905/SparseCompletion_v1) · [移入元プロジェクト](https://github.com/godofinvoker44/SparseCompletion)

## Training summary in English

This project studies a single model for pedestrian signal state, crosswalk orientation, and monocular depth. The imported retraining provides the control for evaluating auxiliary tasks, augmentation, external signal images, and alternative angle supervision. Training runs live on the experiment branches below.

| Experiment branch | Training change |
| --- | --- |
| [Imported V3 baseline](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-import-godofinvoker44-main) | Retrain the imported V3 on `final` and fix the shared checkpoint reference |
| [Bounding box and camera height ablation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-01-auxiliary-task-ablation-v1) | Isolate the contributions of bbox and camera height in a 2×2 comparison |
| [Photometric and horizontal-flip augmentation](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-augmentation-v1) | Compare brightness and contrast changes with and without a horizontal flip |
| [Signal V1 with Red and Green ImVisible images](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-04-signal-imvisible-v1) | Add manually reviewed external Red and Green signal examples |
| [Signal V2 with No-Light ImVisible images](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-signal-imvisible-v2) | Change the external batch to four Red, four Green, and eight No-Light images |
| [Angle supervision with four-corner outputs](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-05-angle-four-point-v1) | Keep four-corner regression and compare midpoint and orientation losses |
| [Native midpoint and direct-angle outputs](https://github.com/ryosei0905/SparseCompletion_v2/tree/2026-12-06-angle-native-geometry-v1) | Replace four-corner regression with midpoint, direct-angle, or combined outputs |

The shared `final` split has 3,727 training, 528 validation, and 1,074 test images. Each run uses 100 epochs, seeds 42/43/44, FP32 with TF32 disabled, and 32 in-house images per update. Checkpoints are chosen on validation by the mean relative improvement in orientation MAE, 2–5 m depth RMSE, and signal macro F1, relative to the three-seed epoch-100 GT/raw reference. Each README identifies completed runs and links to evaluation records and launch instructions.

[Previous research repository](https://github.com/ryosei0905/SparseCompletion_v1) · [Upstream project](https://github.com/godofinvoker44/SparseCompletion)
