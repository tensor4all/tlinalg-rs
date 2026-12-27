#!/usr/bin/env python3
"""Run one issue #143 benchmark cell inside an exclusive Slurm allocation.

The official evo2 measurement uses one cell per `sbatch --exclusive` job.  This
script records host, allocated/measured CPUs, nproc and active MHz with the cell
and writes the raw driver output and a small JSON record under ~/work/143-panel.
It does not build anything; build once in its own exclusive job.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import socket
import statistics
import subprocess
import time

TEST = 'householder::issue143::benchmark'


def read(path, default=''):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return default


def mhz(cpus):
    vals = []
    for c in cpus:
        p = Path(f'/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq')
        if p.exists():
            vals.append(int(p.read_text()) / 1000.0)
    return round(statistics.median(vals), 1) if vals else ''


def parse_list(spec):
    out = []
    for part in spec.split(','):
        a, _, b = part.partition('-')
        out.extend(range(int(a), int(b or a) + 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--binary', type=Path, required=True)
    ap.add_argument('--repo', type=Path, required=True)
    ap.add_argument('--approach', required=True,
                    choices=['control', 'blocked', 'recursive', 'coarse', 'region', 'rows'])
    ap.add_argument('--rows', type=int, required=True)
    ap.add_argument('--cols', type=int, default=256)
    ap.add_argument('--dtype', required=True, choices=['c64', 'f64'])
    ap.add_argument('--threads', type=int, required=True)
    ap.add_argument('--repeats', type=int, default=7)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cpus', help='comma/range CPU list; default first <threads> allowed CPUs')
    args = ap.parse_args()

    out = args.out.resolve()
    if not out.is_relative_to(Path.home() / 'work'):
        raise SystemExit('write results under ~/work/')
    out.mkdir(parents=True, exist_ok=True)
    allowed = sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else []
    cpus = parse_list(args.cpus) if args.cpus else allowed[:args.threads]
    if len(cpus) < args.threads:
        raise SystemExit(f'need {args.threads} CPUs, allowed {allowed}')
    cpus = cpus[:args.threads]

    key = f'{args.approach}-{args.rows}-{args.dtype}-{args.threads}T'
    bits = out / f'{key}.bits'
    extra = dict(HH143_APPROACH=args.approach, HH143_ROWS=str(args.rows),
                 HH143_COLS=str(args.cols), HH143_TYPE=args.dtype,
                 HH143_THREADS=str(args.threads), HH143_REPEATS=str(args.repeats),
                 HH143_BITS=str(bits))
    env = os.environ.copy()
    env.update(RAYON_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', **extra)
    argv = ['taskset', '-c', ','.join(map(str, cpus)), str(args.binary), TEST,
            '--ignored', '--exact', '--nocapture', '--test-threads=1']
    mhz_before = mhz(cpus)
    load_before = os.getloadavg()
    t0 = time.time()
    p = subprocess.run(argv, cwd=str(args.repo), env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    wall = time.time() - t0
    mhz_after = mhz(cpus)
    load_after = os.getloadavg()
    (out / f'{key}.stdout').write_text(p.stdout)
    (out / f'{key}.stderr').write_text(p.stderr)
    command = shlex.join([f'{k}={v}' for k, v in extra.items()] + argv)
    (out / f'{key}.command').write_text(command + '\n')
    record = dict(key=key, approach=args.approach, rows=args.rows, cols=args.cols,
                  batch=1, dtype=args.dtype, requested_threads=args.threads,
                  repeats=args.repeats, host=socket.gethostname(), nproc=os.cpu_count(),
                  allowed_cpus=allowed, measured_cpus=cpus,
                  governor=read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor'),
                  no_turbo=read('/sys/devices/system/cpu/intel_pstate/no_turbo'),
                  scaling_max_freq=read('/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq'),
                  mhz_before=mhz_before, mhz_after=mhz_after,
                  load1_before=round(load_before[0], 2), load1_after=round(load_after[0], 2),
                  slurm_job_id=os.environ.get('SLURM_JOB_ID', ''),
                  slurm_cpus_on_node=os.environ.get('SLURM_CPUS_ON_NODE', ''),
                  returncode=p.returncode, wall_seconds=round(wall, 3),
                  command=command)
    if p.returncode == 0:
        records = []
        for line in p.stdout.splitlines():
            line = line.removeprefix(f'test {TEST} ... ')
            if line.startswith(('sample,', 'accuracy,', 'summary,')):
                records.append(line.split(','))
        samples = [r for r in records if r[0] == 'sample']
        acc = next(r for r in records if r[0] == 'accuracy')
        record['residual'] = acc[1]
        record['orthogonality'] = acc[2]
        for metric in ('panel', 'whole'):
            times = [int(r[3]) for r in samples if r[1] == metric]
            if len(times) != args.repeats:
                raise SystemExit(f'{key}: {metric} has {len(times)} samples')
            degrees = {int(r[4]) for r in samples if r[1] == metric}
            if metric == 'panel' and degrees != {args.threads}:
                raise SystemExit(f'{key}: panel degrees {degrees}')
            record[metric + '_ns'] = statistics.median(times)
            record[metric + '_min_ns'] = min(times)
            record[metric + '_max_ns'] = max(times)
        record['degree'] = args.threads
    (out / f'{key}.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))
    raise SystemExit(p.returncode)


if __name__ == '__main__':
    main()
