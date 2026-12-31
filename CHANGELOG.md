# Changelog

Changes to the published `tlinalg` crate. `tlinalg-blas` is an unpublished comparison provider for `tlbench` (`link-openblas` / `link-mkl` features) and `tlinalg-parity`, not depended on by any published crate; last published version 0.8.0. `tlinalg-gpu` is versioned separately.

## tlinalg 0.17.2

Patch release: the public API grows by a module and five state operations (#170, #171),
`householder::compact_factor*` rounds differently on a team and needs a larger workspace for a
nonempty batch (#162), and the Householder state and the canonical-pivot gauges keep finite unit
phases (and preserve tiny columns) at subnormal and overflowing magnitudes (#174).
Nothing is removed and no signature changed. The colmat pin is 0.37.2, whose complex Householder
rank-one apply kernel processes four SIMD vectors per iteration.

New public names:

- `gauge` (#170): `svd_canonical_pivot`, `eigh_canonical_pivot`, `qr_positive_diagonal`,
  `normalize_eig_vectors`; and `NonFiniteRole::EigenvectorColumn`.
- `householder` (#171): `append`, `append_into`, `append_workspace`, `from_factors`,
  `from_factors_into`, `from_factors_workspace`, `extract_r`, `extract_r_into`, `q_columns`,
  `q_columns_into`, `q_columns_workspace`, `apply_q_left`, `apply_q_left_into`,
  `apply_q_left_workspace`, `AppendShape`, `FromFactorsShape`; and `Op::HouseholderQrApplyQLeft`.
- `svd::svd_values_into_init` and `eigh::eigh_values_into_init` (#164).

Changed on an existing path (#162, #174), below: the rounding of `householder::compact_factor*` on a
team of two or more, the bytes `compact_factor_workspace` asks for when the batch is not empty, and
`householder::compact_factor*` on a column whose head is below `safmin` (0.17.2 preserves the head
instead of clearing it).

Added variant (#171): `Op` gains `HouseholderQrApplyQLeft` at the end, so the `as usize` values of the
existing variants are unchanged from 0.17.1. Names and `Op::as_str` are unchanged.

`householder` gains the compact-state operations that `tenferro-linalg` composed itself (#169):
`append`, `from_factors`, `extract_r`, `q_columns` and `apply_q_left`, each batched, with a `*_into`
entry over caller-owned buffers and (except `extract_r`) a `*_workspace` query, plus the shapes
`AppendShape` and `FromFactorsShape` and the operation name `Op::HouseholderQrApplyQLeft`. The
arithmetic is the host's; the results are unchanged except for the #174 edge cases below. There is
no state type: a state stays the
pair of buffers `compact_factor` writes. Additive; no signature changed.

New module `gauge` (#168), moved from `tenferro-linalg`: `svd_canonical_pivot` and
`eigh_canonical_pivot` multiply each column by the conjugate of its largest entry divided by its
computed magnitude for a nonzero complex magnitude (by `-1` for a negative real entry, leaving a
zero pivot alone), which makes the largest entry real and positive up to rounding (its imaginary
component need not be exactly zero); a finite pivot whose magnitude is subnormal or overflows keeps
a finite unit-length phase formed from the larger component, while a non-finite pivot turns the
column (and for SVD the row) into NaN (see the module documentation).
`qr_positive_diagonal` makes the finite diagonal entries of an existing `R` real and non-negative
(the gauge of `rank_revealing_qr`; an off-axis non-finite entry keeps phase `1` and is left
unchanged), and `normalize_eig_vectors` scales the columns of `eig` to unit 2-norm. All four work in
place on a compact batch and need no workspace. New
`NonFiniteRole::EigenvectorColumn`. Additive; no signature changed. The arithmetic is that of
`tenferro-linalg`, except that `qr_positive_diagonal` follows the same rule as `qr_positive`, which
is unchanged, and that the canonical-pivot gauges keep a finite unit phase for a finite pivot whose
magnitude is subnormal or overflows (#174; `tenferro-linalg` forms it from the unscaled magnitude,
which can be zero for an overflowing pivot and clear the column and row). The edge values of
`qr_positive_diagonal` are:

- a zero `R_jj` of either sign becomes `+0.0`;
- a finite complex `R_jj` off the real axis becomes exactly `(|R_jj|, 0)`;
- when the norm of a finite complex `R_jj` overflows, `R_jj` becomes `+inf` and the phase is still
  the correct unit phase. The rest of the row is multiplied by its conjugate as usual, not cleared,
  so the contribution of this row to the other columns of `Q R` is preserved up to rounding. The
  guarantee holds when all entries of `Q` and `R` in the affected row and column (row `j` of `R`,
  column `j` of `Q`) are finite and no product overflows; otherwise nothing is promised beyond "no
  silent zero". Other rows follow their own diagonal entries, so `Q R` as a whole can still change,
  for example through a subnormal one (below);
- a complex `R_jj` with an infinite or NaN component has the phase `-1` for `-inf` on the real axis
  and `1` otherwise, so finite entries in the rest of the row and column remain finite; a non-finite
  entry there can still turn NaN through the phase multiplication (for example, `R_jj = -inf + 0i`
  selects phase `-1` and becomes `(+inf, 0)` itself, while a separate `+inf + 0i` entry in its row or
  column gains a NaN imaginary part);
- when the norm of a complex `R_jj` is subnormal, the phase need not have unit length, so `Q R` can
  change;
- a real `+inf`, `-inf` or NaN has the phase `1`, `-1` or `1`.

`svd_values_into_init` and `eigh_values_into_init` accept initialised `&mut [Real]` outputs for the
values-only routes, the real type also for complex input, so a safe caller can reuse existing
storage without `unsafe`. Each shares its body, workspace query, batch ordering and error order
with the matching `MaybeUninit` entry; no temporary output is allocated and no vectors are
computed. Additive; no signature changed (#161).

`householder::compact_factor*` on a team factors each reflector panel in one parallel region instead
of one per reflector (#143). A tall panel is split into fixed row slabs, a short one into columns;
the column length per thread chooses. One thread, a token without a team, and panels with fewer than
24 rows per thread keep the previous per-reflector panel loop. No signature or convention changes.
As before,
the result depends on the thread count within rounding; on a team it now also differs from 0.17.1,
by about as much as 0.17.1 differs between a team and one thread; residual and orthogonality stay
at the same level. Without a team the bits are those of 0.17.1 except for a tiny column (#174): a
column whose head is below `safmin = MIN_POSITIVE / EPSILON` and whose nonzero tail norm is below
`safmin` is lifted before the reflector is formed, and a zero or empty tail keeps the head with the
identity reflector, where 0.17.1 cleared a subnormal head to zero even with a zero tail (for example
the 1 x 2 case `[tiny, 2]` in `tests/householder_state.rs`).
`compact_factor_workspace` returns more bytes than 0.17.1 for every nonempty batch, with a serial
token too: about 120 to 250 per lane (alignment), plus one slab record per thread of the lane's team
only when both the resolved parallel degree and the block size are at least 2. An empty batch
(`batch == 0`) needs 0 bytes in both releases, so its buffer is not refused. For a nonempty batch a
buffer sized with 0.17.1 is refused with `Error::InsufficientWorkspace`, so every caller, serial ones
included, must query the size again, with the token of the call, as the contract already asks. `qr`
and `rank_revealing_qr` do not reach this panel and are unchanged.

Householder state and canonical-pivot gauge edge fix (#174). The positive-diagonal paths
`householder::{extract_r*, q_columns*, apply_q_left*}` with `positive_diagonal`, and the
canonical-pivot gauges `gauge::{svd_canonical_pivot, eigh_canonical_pivot}`, form the phase from a
magnitude scaled by the larger component when the magnitude of a finite complex diagonal or pivot
overflows or is subnormal, so it keeps a finite unit phase instead of a zero or non-unit one. An
overflowing finite complex diagonal of `R` may become `+inf` where the true value overflows, and at
an overflowing finite complex pivot the pivot entry itself becomes `+inf` while the phase and the
remaining finite entries of the column and row stay finite; the canonical-pivot gauges no longer
clear the column and row at an overflowing finite pivot. `householder` forms a reflector through a
`safmin` lift, so a subnormal or tiny-normal column with a subnormal tail is preserved instead of
clearing its head: when the head is below `safmin = MIN_POSITIVE / EPSILON` and the nonzero tail
norm is below `safmin`, the column is lifted by `1 / safmin` while the reflector is formed and the
head is scaled back; when the tail is zero or empty the head is kept with the identity reflector,
where 0.17.1 cleared a subnormal head to zero. Ordinary values are unchanged bitwise and take no
slower path.

## tlinalg 0.17.1

`eig` fix (#157), affecting 0.17.0: on real input, a column is a real eigenvector only when its
imaginary part is exactly zero, matching the Schur layout faer and `?geev` document instead of the
`ε · max(|re|, 1)` test. A conjugate pair with a tiny imaginary part is now returned as a pair with
its eigenvectors, and `eig_values` agrees with `eig`.

`qr`, `qr_positive` and `rank_revealing_qr` form their thin `Q` with colmat's structured
formation (#155, #156), which applies each reflector block only to the columns it can change,
instead of a full sequence apply on the identity. No signature or convention changes; `Q` differs
from 0.17.0 in rounding only.

`tlinalg-blas` is not published any more since #152; `main` carries the `eig` fix.

## tlinalg-gpu 0.1.2

Feature `cuda`: runtime-loaded cuSOLVER `gesvdjBatched` bindings (#145).
`CusolverDnHandle::gesvdj_batched_buffer_size` and `CusolverDnHandle::gesvdj_batched` cover the
four dtypes (`m <= 32`, `n <= 32`). Additive: no existing signature changed. The eight new symbols
are resolved when cuSOLVER is loaded, as the existing ones are. `rocm` is unchanged.

## tlinalg-gpu 0.1.1

Feature `rocm` (tenferro-rs#2489, M3): runtime-loaded rocBLAS and rocSOLVER (`vendor::rocm`:
handles, GEMM for the four dtypes, `potrf` / `getrf` / `geqrf`) with a HIP runtime device-count
query, no ROCm library linked at build time. Additive with `cuda`. The library-opening code and
`LoadError` moved into a shared `vendor::loader` that both vendors call (behaviour and the
`cuda::cusolver::LoadError` path unchanged), and each vendor reports `probe()` -> `Availability`;
the crate still does not choose between vendors. rocSOLVER's `info` is typed as a device pointer
(`DeviceInfo`): a host address hangs the GPU instead of returning an error. No kernel is ported.

## tlinalg-gpu 0.1.0

New crate (#102). Feature `cuda`: the runtime-loaded cuSOLVER and cuBLAS bindings moved from
tenferro-linalg, with their own `Error` (`Load`, `RuntimeState`, `ProviderStatus`) in place of the
tensor error. No tensor types, no vendor selection, no `rocm` yet. The moved call logic is
unchanged.

## tlinalg 0.17.0

Dependency move only; no source or behaviour change, no tolerance moved. **Breaking** for a caller
that names `colmat` (the `faer` dependency key), `strided_view` or `tcontract_exec` types:
`colmat` 0.36.0 → 0.37.0, `strided-view` 0.18.0 → 0.19.0 (`strided-basic` and `strided-perm`
follow to 0.19.0), `threadteam` 0.6.1 → 0.7.4, and `tcontract-exec` 0.17.0 → 0.18.0
(`tcontract` 0.22.0 → 0.23.0, `tcontract-kernel` 0.18.0 → 0.18.1). The workspace's `[patch]` pins
follow the published releases, and the unpublished `tcontract-capi` git revision is the commit
tagged `v0.23.0` (`c773b3c0`). `tlinalg-blas` moves 0.8.0 → 0.9.0 for the same public
`RawStridedRef` reason. `tlinalg-gpu` stays 0.1.1: it links no Rust dependency of this move.

## tlinalg 0.16.0

Dependency move only; no source or behaviour change, no tolerance moved. **Breaking** for a caller
that names `colmat` (the `faer` dependency key) or `tcontract_exec` types: `colmat` 0.35.0 → 0.36.0
(`colmat-traits` stays 0.26.0), reached through `tcontract-exec` 0.16.0 → 0.17.0 (`tcontract`
0.21.0 → 0.22.0; `tcontract-kernel` stays 0.18.0, `threadteam` stays 0.6.1). The workspace's
`[patch]` pins follow the published releases, and the unpublished `tcontract-capi` git revision is
the commit tagged `v0.22.0` (`22d802d3`). `tlinalg-blas` stays 0.8.0: its own dependencies
(`strided-view`, `lapack`, `cblas-sys`, `thiserror`, `num-complex`) and its public signatures do
not move, and it never depends on `tlinalg` or `colmat`. `tlinalg-gpu` stays 0.1.1: it links no
Rust dependency of this move.

## tlinalg 0.15.0

Dependency move only; no source or behaviour change, no tolerance moved. **Breaking** for a caller
that names `colmat` (the `faer` dependency key) or `tcontract_exec` types: `colmat` 0.34.0 → 0.35.0
(`colmat-traits` 0.26.0), reached through `tcontract-exec` 0.15.0 → 0.16.0 (`tcontract` 0.19.0 →
0.21.0, `tcontract-kernel` 0.17.0 → 0.18.0). The transitive `threadteam` moves 0.6.0 → 0.6.1 and
`t4a-private-gemm-x86` 0.1.28 → 0.1.30. The workspace's `[patch]` pins follow the published
releases, and the unpublished `tcontract-capi` git revision is the commit tagged `v0.21.0`
(`d756a213`). `tlinalg-blas` stays 0.8.0: its own dependencies (`strided-view`, `lapack`,
`cblas-sys`, `thiserror`, `num-complex`) and its public signatures do not move, and it never
depends on `tlinalg` or `colmat`. `tlinalg-gpu` stays 0.1.1: it links no Rust dependency of
this move.

## tlinalg 0.14.0

Dependency move only; no source or behaviour change, no tolerance moved. **Breaking** for a caller
that names `strided_view` or `tcontract_exec` types: `strided-view` 0.17.0 → 0.18.0 (`strided-basic`
and `strided-perm` follow to 0.18.0) and `tcontract-exec` 0.14.0 → 0.15.0 (`tcontract` 0.19.0,
`tcontract-kernel` 0.17.0). `tlinalg-blas` moves 0.7.0 → 0.8.0 for the same public
`RawStridedRef` reason. The workspace's `[patch]` pins follow the published releases, and the
unpublished `tcontract-capi` git revision is the commit tagged `v0.19.0` (`0f6a63cb`).

## tlinalg 0.13.0

This release is **breaking** for a caller that names `strided_view` or `tcontract_exec` types. It
changes no behaviour of the existing entry points: the sources are untouched by the dependency
move, the test suite passes unchanged and no tolerance moved. It also ships the previously
unreleased additive `full_piv_lu_truncated`.

### Breaking: `strided-view` 0.17 and `tcontract-exec` 0.14

Every entry point takes a `strided_view::RawStridedRef` / `RawStridedMut`, and every one takes a
`tcontract_exec::Exec`. Those two crates move together, so a host that names either has to move
with this release: `strided-view` 0.8.1 → 0.17.0 (the view crate of the strided 0.17 line;
`strided-basic` and `strided-perm` follow to 0.17.0 through `tcontract`) and `tcontract-exec`
0.13.0 → 0.14.0 (`tcontract` 0.15.0, `tcontract-kernel` 0.14.0). A graph that keeps tlinalg 0.12.0
beside strided 0.17 has two `strided-basic` and two `tcontract-exec`; this release makes it one.
`colmat` 0.34 and `threadteam` 0.6 are unchanged.

The effect that motivates it is on the strided side (measured in tensor4all/tenferro-rs#2792):
a rank-0 `broadcast_in_dim_read` into `[1048576]` goes 1278.5 → 86.6 µs and a stride-0 `select`
44.7 → 12.1 µs. tlinalg's own kernels do not change.

### Dependencies

| Crate | 0.12.0 | 0.13.0 |
| --- | --- | --- |
| `tcontract-exec` | 0.13.0 | 0.14.0 |
| `strided-view` | 0.8.1 | 0.17.0 |

The workspace's own development pins moved with them: the `tcontract` / `tcontract-exec` /
`tcontract-kernel` patch to 0.15.0 / 0.14.0 / 0.14.0, and the private, unpublished `tcontract-capi`
git revision to the tcontract-rs commit `f21adc47`, tagged `v0.15.0`. That pin is only a
dependency of the unpublished `tlinalg-capi`; the published `tlinalg` and `tlinalg-blas` manifests
carry no git dependency. `tlinalg-blas` moves 0.6.0 → 0.7.0 for the same public `RawStridedRef`
reason as before; nothing in its own signatures changed.

### Added: rank-truncated full-pivot LU (`full_piv_lu_truncated[_into]`)

`full_piv_lu_truncated` and `full_piv_lu_truncated_into` take a `FullPivLuTruncation`
(`max_rank`, `abs_tol`, `rel_tol`) and add a per-item `rank` output (tensor4all/tenferro-rs#2488
step 2). The kernel is faer's: `faer::linalg::lu::full_pivoting::factor::lu_in_place` with the
truncation fields of `FullPivLuParams` and `FullPivLuInfo::rank` (tensor4all/faer#294, `colmat`
0.34.0); the stopping rule is forwarded unchanged (`|pivot_j| > max(abs_tol, rel_tol * |pivot_0|)`,
`rel_tol` relative to the first pivot; faer drops a threshold that is not finite, `abs_tol`
included, which for validated tolerances needs `rel_tol * |pivot_0|` to overflow, so `rel_tol > 1`). With the capacity `c = min(m, n, max_rank)` the outputs are
`P (m x m)`, `L (m x c)`, `U (c x n)`, `Q (n x n)`, parity and rank; an item that stops at `r < c`
is zero in `L[:, r..]` and `U[r.., :]` (the Schur complement faer leaves in the work matrix is never
copied out), and its permutations stay full. Items of one batch may stop at different ranks. The
workspace is `full_piv_lu_workspace`'s. A negative tolerance, or one that does not stay finite in the scalar's real type (`1e300` for `f32`), is
`InvalidArgument`.

This is additive: `full_piv_lu`, `full_piv_lu_into` and the C API are unchanged, and with
`FullPivLuTruncation::default()` the new entry points return bitwise the factors of `full_piv_lu`
with `rank = min(m, n)`. The C API does not expose truncation yet.

## tlinalg 0.12.0

This release is **breaking**. It has two independent breaking changes.

### Breaking: `full_piv_lu` takes `m x n`, and its work query takes `(m, n)`

`full_piv_lu`, `full_piv_lu_into` and `full_piv_lu_workspace` accept a rectangular `m x n` core
with a batch. Per item and with `k = min(m, n)`, the outputs are the `m x m` row permutation `P`,
the unit-lower `m x k` factor `L`, the upper `k x n` factor `U`, the `n x n` column permutation
`Q` and the parity, with `P A Qᵀ = L U` as before. `estimate_work` and `estimate_payback_work`
take `(m, n)`; the estimate is the same `m n k - (m+n) k²/2 + k³/3` the partial-pivot `lu`
reports, which is the previous `n³/3` at `m = n`. Square input produces the same factors
bitwise. The C API's `tlinalg_full_piv_lu_sizes` reports one element count per factor, so the
struct does not change. `full_piv_lu_solve` stays square-only. Rank truncation stays unexposed.

### Breaking: the dense-matrix dependency is `colmat` 0.34, on threadteam 0.6 and tcontract-exec 0.13

The dependency moved from `t4a-faer` 0.33.0 to the renamed crate `colmat` 0.34.0
(tensor4all/faer → tensor4all/colmat-rs). The dependency key stays `faer` and the source keeps
`use faer::...`; the upstream library target is `colmat`, which the key alias hides. Every tlinalg
signature is unchanged for this part of the release. What changes is the identity: `colmat` and
`t4a-faer` are two different crates providing the same library, so a graph that still has
`t4a-faer` 0.33 alongside has two of every type they exchange.

Only a caller that names those types has to move. Anyone handing this crate arrays, `Vec`s,
`Op`/`Error`/`Exec` and the workspace queries (`svd_workspace`, `cholesky_workspace` and the rest
take shape arguments and an `Exec`, no view) is unaffected and gains no dependency. A generic
caller bounded by `tlinalg::FaerScalar` reaches faer's own items through its supertraits
(`ScalarEntity`, `EigScalar`, as in 0.11.0), and every entry point takes a
`strided_view::RawStridedRef`, which moved 0.7 → 0.8. Such a caller moves to `colmat` 0.34,
`strided-view` 0.8 and `tcontract-exec` 0.13 together with this release; moving tlinalg alone does
not compile.

`Exec` still comes from `tcontract_exec`, now 0.13.0, whose `threadteam` token is 0.6.0 and which
is itself built on `colmat` 0.34.0. A host builds its pool, token and `Exec` from threadteam 0.6.0
and tcontract-exec 0.13.0; with one version of each crate in the graph the token passes through to
tlinalg and to faer's `Par::Team` as before.

The C API's pool entry points follow tcontract-rs#149 / #185 and are now `tcontract_pool_create`
and `tcontract_tapp_executor_create_pool`; they were `*_create_rayon`, their options type is now
`tcontract_pool_opts` (was `tcontract_rayon_opts`), and tcontract-capi's own ABI version moved to
101. The `tlinalg_*` prototypes are unchanged, so a C caller of these two functions renames the
call and nothing else. That is about names, not about mixing builds: a nonzero `exec` handle is a
Rust `TAPP_executor` of the tcontract-capi build this library was linked against, not an opaque
handle any build can read, so the host uses one tcontract-capi version on both sides.

`strided-view` moves 0.7.1 → 0.8.1, the view crate of the strided 0.15 line.

### Behavior: the SVD accuracy check's size gate moved from 128 to 40

`svd_into` checks a decomposition with vectors against its input and repeats it with the QR
algorithm when the result is inaccurate. It only does so where faer's *default* parameters can
take the divide-and-conquer path, which it reads from `SvdParams::recursion_threshold` and applies
to `k = min(m, n)`. `colmat` 0.34 lowered that default from 128 to 40, so decompositions with a
smaller dimension of at least 40 run with the default parameters first instead of straight to QR.
The retry policy is unchanged: a first attempt that returns an error, or whose factors do not
reproduce the input to `24 √max(m, n) ε`, is repeated with QR, and that repeat is not checked
again (it is allowed to fail with `NonConvergence`). What the move costs is the reconstruction
product for an item in the 40 to 127 band whose first attempt does not error, and the check
buffers in `svd_workspace` from 40 on, so a caller that kept a byte count from 0.11.0 has to query
again. The values-only route is unchanged: it still passes the QR parameters, and faer's own dqds
first pass for values is the same as in 0.33. `40 x 40` and `96 x 64` (`k = 40` and `k = 64`) are
examples of the newly covered band in `accurate_decompositions_are_not_repeated`, and
`only_decompositions_that_can_divide_are_checked` pins the gate at 40.

### Dependencies

| Crate | 0.11.0 | 0.12.0 |
| --- | --- | --- |
| `colmat` (`faer`; `t4a-faer` up to 0.33) | 0.33.0 | 0.34.0 |
| `tcontract-exec` | 0.12.0 | 0.13.0 |
| `threadteam` | 0.5.1 | 0.6.0 |
| `strided-view` | 0.7.1 | 0.8.1 |

The workspace's own development pins moved with them: the `tcontract` / `tcontract-exec`
patch to 0.13.0, and the private `tcontract-capi` git revision to the tcontract-rs commit
`ca44b476`, which is the commit tagged `v0.13.0` and the one the published tcontract and
tcontract-exec 0.13.0 name in their `.cargo_vcs_info.json`. `tlinalg-blas` moves 0.5.1 → 0.6.0:
its entry points take `strided_view::RawStridedRef` and `RawStridedMut`, so the strided-view 0.8
requirement is a public-dependency change, as strided 0.7 was for 0.5.0. Nothing in its own
signatures changed.

## tlinalg 0.11.0

This release is **breaking** only through a dependency identity. No `.rs` file changed and no
tlinalg signature changed.

### Breaking: `Exec` comes from tcontract-exec 0.12.0, built on t4a-faer 0.33

Every entry point takes `&mut tcontract_exec::Exec<'_>`. That type now comes from
tcontract-exec 0.12.0, whose source is unchanged from 0.11.0 but which is built against
t4a-faer 0.33.0, where the 0.11.0 one is built against 0.32.0. The `tcontract_exec::Exec` API
itself did not change, but the type is distinct from the 0.11.0 one, so a host has to build its
pool, token and `Exec` from threadteam 0.5.1 and tcontract-exec 0.12.0. With one version of each
crate in the dependency graph the token passes through to tlinalg and to faer's `Par::Team` as
before. The two `t4a-faer` copies are not interchangeable:
`tcontract_exec::with_faer_par` hands its closure a `Par` from the copy its own crate was built
against, so tlinalg on 0.33 against tcontract-exec 0.11 does not compile.

### t4a-faer 0.33's LU rank truncation is not exposed here

t4a-faer 0.33.0 adds `max_rank`, `abs_tol` and `rel_tol` to both LU parameter types and `rank`
to their info types (tensor4all/faer#294). Tlinalg constructs none of those types, so no tlinalg
entry point gains an option or an output, and at their defaults the factorizations keep the
stopping rule they had in 0.32: full-pivot LU already stopped early on a zero or subnormal Schur
complement, so neither runs to `min(m, n)` in every case today. Exposing rank truncation is
separate work.

### Breaking for generic callers: the inherited faer-facing surface moves to 0.33

Tlinalg does not re-export `faer`, but it does publish `FaerScalar` (`src/lib.rs`), and that
trait's supertraits are faer-facing. `ScalarEntity` ties `Entity` and `Real` to
`faer::traits::{ComplexField, RealField}`; `EigScalar` has `eig_req`, `eig_scratch` and
`eig_into`, which take `faer::ParShape`, `faer::dyn_stack::{StackReq, MemStack}`,
`faer::MatRef` and `faer::Par`. The supertraits are defined in a private module, so their paths
cannot be named, but a generic caller bounded by `tlinalg::FaerScalar` still reaches their items.
Such a caller has to move its own `t4a-faer` to 0.33 too: 0.32 and 0.33 are distinct types even
where the definition is unchanged.

### Dependencies

| Crate | 0.10.0 | 0.11.0 |
| --- | --- | --- |
| `t4a-faer` (`faer`) | 0.32.0 | 0.33.0 |
| `tcontract-exec` | 0.11.0 | 0.12.0 |
| `threadteam` | 0.5.1 | 0.5.1 |
| `strided-view` | 0.7.1 | 0.7.1 |

The workspace's own development pins moved with them: the `tcontract` / `tcontract-exec`
patch to 0.12.0, and the private `tcontract-capi` git revision to the tcontract-rs commit
`abf8c723` that 0.12.0 was published from (#184). `tlinalg-blas` stays at 0.5.1: none of its
requirements changed.

## tlinalg 0.10.0

This release is **breaking**. It has two independent breaking changes.

### Breaking: the SVD and Hermitian-eigen spectra are written as the real type (#101)

The singular values of `svd_into`/`svd_into_init` and the eigenvalues of
`eigh_into`/`eigh_into_init` were written through `T`. A complex input got its spectrum back as
complex numbers with a zero imaginary part. These spectra are real by definition, so the output
element is now `<T as ScalarEntity>::Real`, the same type `svd_values_into` already used.

| Function | 0.9.0 spectrum argument | 0.10.0 spectrum argument |
| --- | --- | --- |
| `svd_into` | `s: &mut [MaybeUninit<T>]` | `s: &mut [MaybeUninit<<T as ScalarEntity>::Real>]` |
| `svd_into_init` | `s: &mut [T]` | `s: &mut [<T as ScalarEntity>::Real]` |
| `eigh_into` | `values: &mut [MaybeUninit<T>]` | `values: &mut [MaybeUninit<<T as ScalarEntity>::Real>]` |
| `eigh_into_init` | `values: &mut [T]` | `values: &mut [<T as ScalarEntity>::Real]` |

The other arguments are unchanged. For real `T` (`f32`, `f64`) the real type is `T` itself, so
real callers compile unchanged. Complex callers pass a real slice of the same length.

### Breaking: `Exec` comes from tcontract-exec 0.11 and carries a threadteam 0.5 token

Every entry point takes `&mut tcontract_exec::Exec<'_>`. That type now comes from
tcontract-exec 0.11.0, and the `threadteam::Exec` token inside it comes from threadteam 0.5.
The `tcontract_exec::Exec` API itself did not change between 0.10 and 0.11, but the type is
distinct from the 0.10 / threadteam 0.4 one. A host has
to build its pool, token and `Exec` from threadteam 0.5.1 and tcontract-exec 0.11.0. With only
one version of each crate in the dependency graph, the token passes through to tlinalg and to
faer's `Par::Team` as before.

### Dependencies

| Crate | 0.9.0 | 0.10.0 |
| --- | --- | --- |
| `threadteam` | 0.4.0 | 0.5.1 |
| `tcontract-exec` | 0.10.0 | 0.11.0 |
| `t4a-faer` (`faer`) | 0.30.0 | 0.32.0 |
| `strided-view` | 0.7.0 | 0.7.1 |

The workspace's own development pins moved with them: the `tcontract` / `tcontract-exec`
patch to 0.11.0, and the private `tcontract-capi` git revision to tcontract-rs tag `v0.11.0`
(`c1ad85f6`). `tlinalg-blas` stays at 0.5.1: none of its requirements changed.
