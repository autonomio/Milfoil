"""Run every test module in tests/ in its own process, as many at a time as there are cores.

Each module runs exactly as `python -m unittest discover -s tests` runs it, with the same paths and imports, only alone.
The solvers count their work in steps, never in seconds, so sharing the cores changes no answer, only how long the run
takes. The largest modules start first. Each module's output is printed whole when it ends, and a failing module's output
is printed again at the end, so a failure is never lost among the rest.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import os
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
NO_TESTS = 5  # What unittest exits with when a module holds no tests: not a failure, as in the whole discovery.


def run(module):
    started = time.perf_counter()
    done = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', module.name, '-v'],
                          cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return module.name, done.returncode, time.perf_counter() - started, done.stdout


def main():
    modules = sorted((ROOT/'tests').glob('test_*.py'), key=lambda path: (-path.stat().st_size, path.name))
    workers = int(os.environ.get('TEST_WORKERS') or os.cpu_count() or 1)
    fold = os.environ.get('GITHUB_ACTIONS') == 'true'
    started, rows, failed = time.perf_counter(), [], []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for job in as_completed([pool.submit(run, module) for module in modules]):
            name, code, seconds, output = job.result()
            passed = code in (0, NO_TESTS)
            ran = sum(int(count) for count in re.findall(r'^Ran (\d+) tests? in ', output, re.M))
            print(('::group::' if fold else '== ')+f"{name}: {'passed' if passed else 'FAILED'}, {ran} tests in {seconds:.0f} s",
                  flush=True)
            print(output.rstrip('\n'))
            if fold:
                print('::endgroup::', flush=True)
            rows.append((seconds, name, passed, ran))
            if not passed:
                failed.append((name, output))
    print(f"\n{'seconds':>8}  {'tests':>5}  module")
    for seconds, name, passed, ran in sorted(rows, reverse=True):
        print(f"{seconds:8.1f}  {ran:5d}  {name}{'' if passed else '  FAILED'}")
    for name, output in failed:
        print(f'\n===== {name} failed =====\n{output.rstrip()}')
    print(f'\n{len(modules)-len(failed)} of {len(modules)} test modules passed, {sum(row[3] for row in rows)} tests, '
          f'{workers} at a time, in {time.perf_counter()-started:.0f} s')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
