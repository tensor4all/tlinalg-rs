# AGENTS.md

Guidance for agents working in this repository.

Before acting, read the latest shared tensor4all agent rules, starting from:

```bash
gh api repos/tensor4all/tensor4all-agent-rules/contents/rules/index.md -H 'Accept: application/vnd.github.raw'
```

If the command fails, stop and say so. Use the sibling checkout
`../tensor4all-agent-rules/rules/index.md` only for work without network access.
Load only the rule files the task needs.

## Repository-specific rules

* `tlinalg` is a provider: tensor-free kernels plus the small vocabulary its own entry points take
  (`tcontract_exec::Exec`, `Scalar`, `Error`, `Op`; the batch route comes from the shared
  `tcontract_exec::BatchPolicy`). It contains no tensor types.
* Every public entry point is batched (`docs/design/batched-api.md`); per-matrix kernels stay
  crate-private, and `crates/tlinalg/src/batch.rs` is the only batch loop.
* The interface a host requires of its linear-algebra providers belongs to the host (tenferro
  defines it and adapts each provider to it). Do not reintroduce a shared trait crate here, and do
  not shape these types for another provider: the sibling crate `tlinalg-blas` never depends on
  `tlinalg`, nor `tlinalg` on it. Shared test helpers go in the dev-only, unpublished
  `tlinalg-testkit` (only ever a `[dev-dependencies]` entry of a provider), never in either
  provider; cross-provider checks go in `tlinalg-parity`, kernel benchmarks in `tlinalg-bench`. A
  parity failure is a bug in a provider or in a documented convention, not a tolerance to loosen.
* Only `threadteam` starts tasks: parallelism reaches this crate as the `threadteam::Exec` token inside
  `tcontract_exec::Exec` (`fork` for lanes; a team `Par::Team` for faer when the token carries a team, `Par::Seq` otherwise; never `Par::rayon`). There is no direct
  `rayon` dependency (`cargo deny check bans`), and this crate neither depends on spindle nor opens a
  spindle region (`with_lock`); that belongs to `colmat` (tensor4all/faer#59).
* The public types are published behaviour: changing `Error`, the `tcontract_exec::Exec` token, or
  the batched contract in `docs/design/batched-api.md` is a contract change and needs the design
  reviewed first.
* `tlinalg-blas` owns its vocabulary (`Error`, `Op`, `Workspace`, `IndexWorkspace`, `Scalar`).
  Its entry points take no parallelism token (LAPACK and BLAS own their threading), loop serially
  over the batch, and query and acquire workspace once per call.
* `tlinalg-gpu` is the vendor-library provider, one Cargo feature per vendor (`cuda`, `rocm`). The vendors share one loader (`vendor/loader.rs`); each vendor module reports its own availability through `probe()`, and the host does the selecting. Features
  are additive and nothing here picks a vendor with `cfg(not(feature = ...))`; the host chooses at
  run time. It owns its `Error` and has no tensor types. Its `vendor/*` modules mirror the vendor
  APIs one routine per wrapper (per-matrix, `unsafe` or raw-pointer): they are the binding layer,
  exempt from the batched-entry-point rule above, which governs the providers' algorithm surface.
  `TENFERRO_CUSOLVER_PATH` / `TENFERRO_CUBLAS_PATH` (and `TENFERRO_HIP_PATH` / `TENFERRO_ROCBLAS_PATH` / `TENFERRO_ROCSOLVER_PATH` for `rocm`) and the `tenferro-linalg:` log prefix are kept
  as moved, so deployments do not change; renaming them is a decision for before 0.1.0 is
  published. A vendor trait is added when a second
  vendor shapes it, not before.
* Keep SIMD and reusable strided kernels in `strided-rs`, not here.
* Do not add a provider registry, autotuner, or automatic provider switching. Implementations are
  selected by the host.
* Do not widen the interface to make a host-side detail easier. The host adapts.
