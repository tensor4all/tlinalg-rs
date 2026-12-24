#!/usr/bin/env python3
"""Run inside an allocation already granted by the bench lead. Never submits jobs."""
import argparse
import csv
import filecmp
import json
import os
from pathlib import Path
import shlex
import socket
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REV = '64de0de38e1df81060ea2572d83521b9cc865b87'  # colmat #455 merge
TEST = 'householder::issue143::benchmark'


def ranges(text):
    result = set()
    for item in text.strip().split(','):
        a, _, b = item.partition('-')
        result.update(range(int(a), int(b or a) + 1))
    return result


def placement(dry, override):
    if dry and not hasattr(os, 'sched_getaffinity'):
        return [], []
    allowed = os.sched_getaffinity(0)
    sys = Path('/sys/devices/system/cpu')
    domains = {}
    for cpu in sorted(allowed):
        base = sys / f'cpu{cpu}'
        domain = frozenset(ranges((base / 'cache/index3/shared_cpu_list').read_text()))
        siblings = ranges((base / 'topology/thread_siblings_list').read_text())
        domains.setdefault(domain, {})[min(siblings)] = cpu
    for domain, cores in domains.items():
        cpus = sorted(cores.values())[:16] if not override else sorted(ranges(override))
        if len(cpus) == 16 and set(cpus) <= set(cores.values()) and allowed - domain:
            observed = sorted(allowed - domain)
            os.sched_setaffinity(0, observed)
            return cpus, observed
    if dry:
        return [], []
    raise SystemExit('Need 16 distinct physical cores in one L3 and an allowed observer CPU outside it')


def run(args):
    out = args.out.resolve()
    if not out.is_relative_to(Path.home() / 'work'):
        raise SystemExit('Raw output must be under ~/work/')
    out.mkdir(parents=True)
    measured, observed = placement(args.dry_run, args.cpus)
    env = os.environ.copy()
    # Use a known single-T test runner; the team itself gets HH143_THREADS explicitly.
    env.update(RAYON_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    with (out / 'commands.log').open('w') as commands:
        def cmd(argv, *, extra=None, cpus=(), path=None):
            argv = [str(arg) for arg in argv]
            settings = env | (extra or {})
            # Linux taskset itself inherits observer placement and immediately moves the test.
            if cpus:
                argv = ['taskset', '-c', ','.join(map(str, cpus)), *argv]
            command = shlex.join([f'{k}={v}' for k, v in (extra or {}).items()] + argv)
            print(command, file=commands, flush=True)
            p = subprocess.run(argv, cwd=ROOT, env=settings, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if path:
                path.write_text(p.stdout)
                path.with_suffix('.stderr').write_text(p.stderr)
            if p.returncode:
                raise RuntimeError(f'{command}: {p.returncode}\n{p.stderr}\n{p.stdout[-3000:]}')
            return p.stdout

        host = socket.gethostname()
        (out / 'host.json').write_text(json.dumps(dict(host=host, logical_cpus=os.cpu_count(),
            measured=measured, observed=observed, colmat=REV, tlinalg=cmd(['git', 'rev-parse', 'HEAD']).strip(),
            rustc=cmd(['rustc', '-vV']), cargo=cmd(['cargo', '-V']),
            topology=cmd(['lscpu', '-e']) if hasattr(os, 'sched_getaffinity') else cmd(['/usr/sbin/sysctl', 'hw.physicalcpu', 'hw.logicalcpu']),
            env={k:v for k,v in env.items() if k.startswith(('RUST', 'CARGO_', 'SLURM_', 'TLINALG_', 'THREADTEAM_', 'RAYON_', 'OPENBLAS_', 'MKL_', 'OMP_'))},
            dry_run=args.dry_run), indent=2))
        lock = ROOT / 'Cargo.lock'
        original = lock.read_bytes()
        if cmd(['git', 'status', '--porcelain', '--', 'Cargo.lock']).strip():
            raise SystemExit('Cargo.lock must be unmodified before a run')
        rows = []
        try:
            for build, approaches in [('base', ('control', 'recursive')), ('grain', ('coarse',))]:
                colmat = out / f'colmat-{build}'
                cmd(['git', 'clone', '--no-checkout', args.colmat, colmat])
                cmd(['git', '-C', colmat, 'checkout', '--detach', REV])
                if build == 'grain':
                    cmd(['git', '-C', colmat, 'apply', '--unidiff-zero', Path(__file__).with_name('colmat-grain.patch')])
                build_cmd = ['cargo', '--config', f'patch.crates-io.colmat.path={json.dumps(str(colmat / "faer"))}',
                             'test', '--release', '-p', 'tlinalg', '--lib', '--no-run', '--message-format=json']
                artifacts = cmd(build_cmd, path=out / f'build-{build}.jsonl')
                (out / f'Cargo-{build}.lock').write_bytes(lock.read_bytes())
                executable, = [x['executable'] for x in map(json.loads, artifacts.splitlines())
                               if x.get('executable') and x['target']['name'] == 'tlinalg']
                for threads in ([1] if args.dry_run else [1, 4, 8, 16]):
                    cpus = measured[:threads]
                    for m in [4096, 1024]:
                        for dtype in ['c64', 'f64']:
                            for approach in approaches:
                                key = f'{approach}-{m}-{dtype}'
                                cell = out / f'{key}-{threads}T'
                                bits = cell.with_suffix('.bits')
                                settings = dict(HH143_APPROACH=approach, HH143_ROWS=str(m), HH143_TYPE=dtype,
                                                HH143_THREADS=str(threads), HH143_REPEATS=str(args.repeats), HH143_BITS=str(bits))
                                output = cmd([executable, TEST, '--ignored', '--exact', '--nocapture', '--test-threads=1'],
                                             extra=settings, cpus=cpus, path=cell.with_suffix('.stdout'))
                                records = [line.removeprefix(f'test {TEST} ... ').split(',') for line in output.splitlines()]
                                repeats = [r for r in records if r[0] == 'sample']
                                _, residual, ortho = next(r for r in records if r[0] == 'accuracy')
                                same = filecmp.cmp(bits, out / f'{key}-1T.bits', shallow=False)
                                for metric in ['panel', 'whole']:
                                    times = [int(r[3]) for r in repeats if r[1] == metric]
                                    assert len(times) == args.repeats
                                    degrees = {int(r[4]) for r in repeats if r[1] == 'panel'}
                                    assert len(degrees) == 1 and degrees == {threads}, degrees
                                    rows.append(dict(approach=approach, metric=metric, host=host, cores=threads,
                                        cpus=','.join(map(str, cpus)) or 'unbound dry run', observers=','.join(map(str, observed)),
                                        build_flags=shlex.join(build_cmd), rows=m, cols=256, batch=1, dtype=dtype,
                                        requested_threads=threads, item_width=next(iter(degrees)), repeats=len(times),
                                        median_ns=statistics.median(times), min_ns=min(times), max_ns=max(times),
                                        residual=residual, orthogonality=ortho, bits_same_as_1T=same))
        finally:
            lock.write_bytes(original)
            if rows:
                with (out / 'summary.csv').open('w') as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True, help='new directory under ~/work/')
    parser.add_argument('--colmat', default='https://github.com/tensor4all/colmat-rs.git', help='clone source with #455')
    parser.add_argument('--cpus', help='optional 16 distinct same-L3 physical-core CPUs (Linux list syntax)')
    parser.add_argument('--dry-run', action='store_true', help='only 1T, permit unbound runs; not benchmark evidence')
    parser.add_argument('--repeats', type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 5:
        parser.error('at least five repetitions per cell are required')
    run(args)
