# SparseCompletionとSparseCompletion_v2のデータ配置

両リポジトリは、同じ親ディレクトリにある `SparseCompletion_data` を参照する。Windowsでは、それぞれの `data/` がこのディレクトリへのジャンクションになっている。

```text
my/
├── SparseCompletion/
│   └── data/ → ../SparseCompletion_data/
├── SparseCompletion_v2/
│   └── data/ → ../SparseCompletion_data/
└── SparseCompletion_data/
    ├── shared_data/          # データ版ごとの画像、深度、IMU、ImVisible
    ├── annotations/final/    # 確定した分割CSVと準備記録
    └── final/valid/          # finalの画像・COCOへの参照
```

学習時の分割は `data/annotations/final/dataset.csv` から読み込む。COCOエクスポートの `valid` は格納用のフォルダ名で、CSVの `val` が学習上の検証分割になる。

旧リポジトリの `shared_data/`、`final/valid/`、`annotations/final/` は同じ共有データに接続している。過去のブランチや保存済み学習設定で使われるパスからも読める。ログ・重み・学習ごとの入力記録は、各リポジトリの作業フォルダに置く。

別のPCでは `SparseCompletion_data` を復元し、`final/valid` を `shared_data/capture_annotation_2026-12-01_final/valid` に接続する。v2は共有フォルダを同じ階層に置くと参照できる。他の場所を使用する場合は起動ファイルの `--data-root` で指定する。

```powershell
.\START_FINAL_BASELINE.cmd --verify
```
