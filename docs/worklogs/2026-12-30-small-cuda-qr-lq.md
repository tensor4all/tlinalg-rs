# CUDA QR/LQ 初回実装と実機検証

[Issue #166](https://github.com/tensor4all/tlinalg-rs/issues/166) のうち compact QR/LQ のジョブ表、
カーネル、呼び出し側の実行例を検証した。性能比較は未実施。

## 実装の境界

- tlinalg-rs は `91ad3c3`、t4a-cuda-kernels は `eac30bab` をベースにした変更。
  SymTN は `f830579b068721c446fb6e4bb6d667f877dbf4cc` のまま使用した。
- QR と LQ で必要バイト数が等しいため形状判定は `small::eligibility` に統一した。
  空バッチは成功し起動しない。ゼロ次元は拒否する。
- `qr_batched` と `lq_batched` は検証後に所有権付きの表を 1 回だけコールバックへ渡す。
  呼び出し側が allocation ID と容量を正しく提供し、stream と scratch の寿命を管理する。
  公開関数単独では CUDA ドライバを呼ばない。コンパイル設定と準備済み関数の整合も
  現状は呼び出し側の責務。カーネルは入力、Q、R または L、表の順にポインタを受け取る。
- 両リポジトリの未公開変更を試すため、実機統合テストを独立した Cargo ワークスペースに置いた。
  sibling checkout への path 依存と cudarc はテスト専用。カーネルの公開後に依存先を固定する。

## 再現方法

NVIDIA GeForce RTX 3060、driver 580.196.07、Linux で実行した。
以下は 3 リポジトリの親ディレクトリで実行する。この環境では CUDA 12 の共有ライブラリが
Python パッケージに含まれていた。GPU 番号とライブラリ検索先は環境に合わせて選ぶ。

```sh
export CUDA_VISIBLE_DEVICES=1
export LD_LIBRARY_PATH=$(printf '%s:' "$HOME"/.local/lib/python3.12/site-packages/nvidia/*/lib)"${LD_LIBRARY_PATH:-}"
(cd symtn-rs && cargo +1.101.0 test --locked -p symtn-dense --features cuda --lib every_payload_and_shape_meets_the_qr_contract -- --ignored)
(cd t4a-cuda-kernels && cargo test --locked && cargo test --locked --features gpu-tests --test gpu_small_qr)
(cd tlinalg-rs && cargo test -p tlinalg-gpu --all-features)
(cd tlinalg-rs && TLINALG_REQUIRE_CUDA=1 cargo test -p tlinalg-gpu --features cuda --test cuda_device -- --ignored)
(cd tlinalg-rs && CARGO_TARGET_DIR=target/qr166 cargo test --locked --manifest-path tests/small-cuda/Cargo.toml)
```

上記はすべて成功した。既存の cuda_device は cuSOLVER の gesvdj_batched の検査。
vendor QR/LQ の比較はまだ行っていない。tlinalg-gpu の機能なし、cuda 単独、
rocm 単独の通常テストも通過した。ROCm 実機での実行は含まない。

統合テストは各型の QR と LQ をそれぞれ 12 ジョブまとめて実行し、入力順を反転して再実行した。
デバイスの opt-in 上限から静的共有メモリを引き、最大の 1 列行列を含めた。
再構成、直交性、三角構造、対角位相、出力直前の領域、逆順時のビット一致を確認した。
再構成の絶対誤差は行列の最大要素絶対値に対して単精度 1e-4、倍精度 1e-12 以下、
直交性は同じ係数を絶対誤差に使用した。

## 残作業

固定版と移植版の直接比較、Tenferro の cuSOLVER QR/LQ との性能測定、
実際の対称性ブロックを使った下流検証、複数 stream の同時実行、
モジュール準備時のコンパイル設定検査、実運用の起動アダプタが残っている。
