# Issue #143 Householder panel prototype — driver

Branch-only prototype for the bench lead. Do not merge; no public API change.

## Pins

- `tlinalg-rs` base: `5076ababa459e035bd5e35bde6c07a1ae0c6f977` (`main` when this branch was cut).
- `colmat-rs` control pin: `64de0de38e1df81060ea2572d83521b9cc865b87` (the merge of
  tensor4all/colmat-rs#455). It is pinned in the workspace root `Cargo.toml` through
  `[patch.crates-io]` and in `Cargo.lock`, so both `tlinalg` and `tcontract-exec` use the same
  `colmat` and the same `faer::Par` type. (colmat's own manifest pulls `t4a-gemm` at
  `6ce0eafc300746cdc75ce7e5da167605715491fd`.)

## Approaches

`HH143_APPROACH` selects the candidate. `control` and `coarse` use the current tlinalg panel;
`blocked` and `recursive` are the tlinalg-side prototypes:

- `control` — current unblocked tlinalg panel (one reflector at a time), colmat #455.
- `blocked` — split each 16-wide panel into fixed blocks of four reflectors and apply each
  completed block to the rest of the panel through its compact-WY factor.
- `recursive` — split each 16-wide panel in halves recursively (leaves of four), applying the left
  half's compact-WY factor to the right half before factoring it.
- `coarse` — control tlinalg panel built against a locally patched colmat that limits the
  rank-one generic block-apply region to at least four target columns per task (see below).
- `region` — one `TeamExec::run_with` section per panel, columns owned cyclically, the owner of the
  next column forms its reflector ahead; one barrier per reflector. The panel's bits do not depend
  on the team size.
- `rows` — one section per panel, fixed row slabs; the norm and the inner products are reduced over
  the team, two barriers per reflector. Panels too short for one triangle per slab use `control`.

`region` and `rows` use the panel's whole team unconditionally: no cost gate chooses the width yet.

## Build and run one cell

The driver is the ignored lib test `householder::issue143::benchmark` of the `tlinalg` package.
`HH143_THREADS` is both the requested thread budget and the team width; pin the process to the
measured CPU set with `taskset`/the allocation as the bench lead already does. `batch` is fixed at
1 inside the driver (`block 1` in the cell list).

```sh
export PATH="$HOME/.cargo/bin:$PATH"
export CARGO_TARGET_DIR="$PWD/target/issue143"
export RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

HH143_APPROACH=blocked HH143_ROWS=4096 HH143_COLS=256 HH143_TYPE=c64 \
HH143_THREADS=4 HH143_REPEATS=5 HH143_BITS="$PWD/blocked-4T.bits" \
  cargo test --release -p tlinalg --lib householder::issue143::benchmark -- \
  --ignored --exact --nocapture --test-threads=1
```

All cells of the requested grid, one process per cell:

```sh
for a in control blocked recursive; do
  for t in 1 4 8 11; do
    HH143_APPROACH=$a HH143_ROWS=4096 HH143_COLS=256 HH143_TYPE=c64 \
    HH143_THREADS=$t HH143_REPEATS=5 HH143_BITS="$PWD/$a-$t.bits" \
      cargo test --release -p tlinalg --lib householder::issue143::benchmark -- \
      --ignored --exact --nocapture --test-threads=1
  done
done
```

For `coarse`, clone colmat at the control pin, apply the branch's patch, and override the
`patch.crates-io` entry with the local path (use a separate target dir):

```sh
git clone https://github.com/tensor4all/colmat-rs.git /path/to/colmat-143
git -C /path/to/colmat-143 checkout --detach 64de0de38e1df81060ea2572d83521b9cc865b87
git -C /path/to/colmat-143 apply --unidiff-zero "$PWD/benchmarks/issue143/colmat-grain.patch"

CARGO_TARGET_DIR="$PWD/target/issue143-coarse" \
HH143_APPROACH=coarse HH143_ROWS=4096 HH143_COLS=256 HH143_TYPE=c64 \
HH143_THREADS=4 HH143_REPEATS=5 HH143_BITS="$PWD/coarse-4T.bits" \
  cargo --config 'patch.crates-io.colmat.path="/path/to/colmat-143/faer"' \
  test --release -p tlinalg --lib householder::issue143::benchmark -- \
  --ignored --exact --nocapture --test-threads=1
```

## Cell list (issue #143 acceptance)

- family: `householder_factor` (`tlinalg::householder::compact_factor`, `Op::HouseholderQr`)
- shapes: `4096x256` and `1024x256`, batch 1
- dtypes: `c64` and `f64`
- threads: `1`, `4`, `8`, `16` (7 reps per cell; one cell per `sbatch --exclusive` job)
- metrics: panel alone and whole call, residual and orthogonality, and bits vs the same candidate at 1T
- approaches: `control`, `blocked`, `recursive` (and `coarse` built against the patched colmat)

On evo2, run one cell per `sbatch --exclusive` job, after any jobs already queued
there, and write results under `~/work/143-panel/` on the host. Build inside its
own exclusive job (no build or benchmark load outside a job), record host, nproc,
allocated CPUs and active MHz with every row, and do a dry run first.

`benchmarks/issue143/run_cell.py` runs one cell inside an allocation and writes
`<key>.json`, `<key>.stdout`, `<key>.stderr`, `<key>.command` and `<key>.bits`
under `~/work/143-panel/`. It records the effective CPU set, governor/boost,
MHz before and after, nproc, load and Slurm job id. Compare each cell's `.bits`
with the same candidate's 1T `.bits` to report whether the bits stay identical
across thread counts.

## What the driver prints per cell (recorder parse)

One line per record; comma-separated, no prefix other than the `test ...` cargo test line on the
same stdout. `nanos` is integer nanoseconds; `degree` is the faer team degree observed inside the
call (`HH143_THREADS`).

```
sample,whole,<rep>,<nanos>,<degree>          # rep = 1..HH143_REPEATS, warmup rep=0 omitted
sample,panel,<rep>,<nanos>,<degree>          # rep = 1..HH143_REPEATS, same call, panel intervals summed
accuracy,<residual>,<orthogonality>          # ||A-QR||_F/||A||_F, ||Q^H Q - I||_F (thin Q)
summary,whole,<threads>,<degree>,0,<median_ns>,<min_ns>,<max_ns>,0
summary,panel,<threads>,<degree>,<blocks>,<median_ns>,<min_ns>,<max_ns>,<median_ns_per_block>
```

`whole` is one timed `compact_factor` call without panel timers; `panel` is a separate pass with
timers around every panel block in the call (16 blocks at 4096x256), excluding the outer compact-WY
upgrade and trailing update and including the recursive/blocked candidate's internal compact-WY
work. `HH143_BITS=/path` writes the packed state and coefficients as little-endian `u64` pairs
(real, imaginary) for cross-thread bit comparison; the driver already asserts the bits are
identical across repeats and both passes within a cell. `accuracy` is printed once per process.
