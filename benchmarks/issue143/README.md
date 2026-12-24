# Householder panel experiment (#143)

This is a prototype branch, not a production change or a Slurm submission script.

| Approach | Change relative to control |
|---|---|
| `control` | Current tlinalg panel, colmat at the merge of #455 (`64de0de38e1d`). |
| `recursive` | Split each 16-wide tlinalg panel recursively, with leaves of four; use a compact-WY update between siblings. The outer block cap stays 16. |
| `coarse` | Current tlinalg panel; apply `colmat-grain.patch` on the same colmat revision. Limit the existing generic rank-one region to groups of at least four target columns per task (unless fewer columns exist), without nested parallel products. The SIMD path's existing gate is unchanged. These shapes are below colmat's 1 MiB basis threshold for row splitting when the rank is one. |

The published colmat 0.37.0 in the original lock predates #455. #455 parallelized the deep Householder factor's strict-upper partial reduction and changed the colmajor matvec row-split floor/alignment and column-split reductions. Those are separate from the rank-one panel gate; measure the control again before interpreting the historic plateau. The existing tlinalg comment reports an earlier negative recursion result; this reruns it with the post-#455 backend and an explicit four-column leaf.

Mac smoke test (1T only; timings are not evidence):

```sh
python3 benchmarks/issue143/run.py --dry-run --repeats 5 --out "$HOME/work/tlinalg-143-mac-dry"
```

Inside the bench lead's approved quiet evo2 allocation, once the earlier jobs finish:

```sh
python3 benchmarks/issue143/run.py --out "$HOME/work/tlinalg-143-evo2"
```

Use `--cpus` to choose the ordered Linux set (the driver uses numeric order for the 1/4/8/16T prefixes). Provide one logical CPU per physical core within one shared L3 and at least one allocated CPU outside that L3 for the observer. The driver binds the observer shell subprocesses and each measured binary separately; have the bench lead keep other observers/idle guards off the measured L3 and record their logs with the raw data. No automatic retries. Run in a dedicated clean worktree: the script temporarily resolves the path-patched Cargo.lock and restores it, so do not run another Cargo command there concurrently.

The matrix is 4096×256 and 1024×256, batch 1, c64 and f64, seven samples per cell by default after one warmup per pass. `whole` times the public allocating `compact_factor` call without panel timers. `panel` sums each in-call panel interval on a separate pass with the same input, excluding the outer WY upgrade and trailing update but including the recursive candidate's internal WY work. `summary.csv` reports median/min/max, requested cores, received colmat item width, and placement; the width is the team's available budget, not a claim that every kernel dispatch uses it. Accuracy is `‖A−QR‖F/‖A‖F` and `‖QᴴQ−I‖F` using thin Q. Exact packed-state and coefficient bits are checked across repetitions and both passes, then compared with the same candidate's 1T output. `commands.log`, `host.json`, resolved locks, raw samples, and bit dumps are kept under the specified `~/work/` directory.
