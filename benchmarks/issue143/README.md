# Issue #143 Householder panel prototype

Branch-only prototype for the benchmark lead, not a production change or a mergeable PR.

Approach: a recursive panel inside tlinalg, splitting each blocked panel in halves and applying
the left half's compact-WY factor to the right half before factoring it (leaves stay four
reflectors wide). It keeps the change in tlinalg, needs no colmat fork, and turns most of the
per-reflector level-2 updates into wider compact-WY updates.

Control pin: `5076ababa459e035bd5e35bde6c07a1ae0c6f977` (`main` when the branch was cut).

The library reads `HH143_APPROACH` once: unset or `control` is the current panel, `recursive` is
the prototype. No public API changes.

## Driver

One cell (replace `4` with `1`, `4`, `8` or `11`, and `recursive` with `control` for the
baseline). Run it under the bench window's pinned CPU set:

```sh
HH143_APPROACH=recursive HH143_ROWS=4096 HH143_COLS=256 HH143_TYPE=c64 HH143_THREADS=4 HH143_REPEATS=5 \
  cargo test --release -p tlinalg --lib householder::issue143::benchmark -- \
  --ignored --exact --nocapture --test-threads=1
```

All cells and both arms in one shell command:

```sh
for t in 1 4 8 11; do for a in control recursive; do
  HH143_APPROACH=$a HH143_ROWS=4096 HH143_COLS=256 HH143_TYPE=c64 HH143_THREADS=$t HH143_REPEATS=5 \
    cargo test --release -p tlinalg --lib householder::issue143::benchmark -- \
    --ignored --exact --nocapture --test-threads=1
done; done
```

Output (nanoseconds; `sample` rows are one per repeat after a warmup, `summary` is the median):

```
sample,whole,<rep>,<ns>,<degree>
sample,panel,<rep>,<ns>,<degree>
accuracy,<residual>,<orthogonality>
summary,whole,<threads>,<degree>,0,<median_ns>,<min_ns>,<max_ns>,0
summary,panel,<threads>,<degree>,<blocks>,<median_ns>,<min_ns>,<max_ns>,<median_ns_per_block>
```

`panel` sums the in-call panel intervals per call (16 blocks at 4096x256) and includes the
recursive candidate's internal compact-WY work; `whole` is the public `compact_factor` call.
Optional `HH143_BITS=/path` writes the packed state and coefficients for cross-thread bit
comparison.
