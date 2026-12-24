"""시험 파일을 나눠 동시에 돌린다. 한 파일이라도 실패하면 0이 아닌 값으로 끝난다.

실행: python sim_isaac/tests/run_parallel.py [-j 동시에 돌릴 수]
`python -m unittest discover -s sim_isaac/tests`와 같은 시험을 파일마다 따로 띄운 파이썬으로 돌린다.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TESTS = Path(__file__).resolve().parent
ROOT = TESTS.parents[1]
# 응답 시간을 재는 시험은 다른 시험과 겹치면 느려져 실패할 수 있어 마지막에 하나씩 돌린다
ALONE = ("test_real_link.py", "test_real_cameras.py")


def run(name: str) -> tuple[str, int, int, int, float, str]:
    start = time.monotonic()
    env = dict(os.environ)
    # 한 번에 돌릴 때는 앞 시험이 넣어 준 경로를 따로 돌릴 때도 쓸 수 있게 한다
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(TESTS.parent), env.get("PYTHONPATH"))))
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(key, "1")  # 프로세스끼리 코어를 다투지 않게
    done = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(TESTS), "-p", name],
                          cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          encoding="utf-8", errors="replace")
    count = re.findall(r"^Ran (\d+) tests?", done.stdout, re.M)
    skipped = re.findall(r"^(?:OK|FAILED) \(.*?skipped=(\d+)", done.stdout, re.M)
    return (name, done.returncode, int(count[-1]) if count else 0, int(skipped[-1]) if skipped else 0,
            time.monotonic() - start, done.stdout)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-j", "--jobs", type=int, default=os.cpu_count() or 1)
    jobs = max(1, parser.parse_args().jobs)
    names = sorted((p.name for p in TESTS.glob("test*.py")), key=lambda n: -(TESTS / n).stat().st_size)
    start, total, skips, failed = time.monotonic(), 0, 0, []

    def report(result) -> None:
        nonlocal total, skips
        name, code, count, skipped, seconds, output = result
        total, skips = total + count, skips + skipped
        ok = code == 0 and count > 0  # 파일을 읽지 못해 시험이 하나도 없으면 실패다
        print(f"{'통과' if ok else '실패'} {name}: {count}개{f' (건너뜀 {skipped})' if skipped else ''}, {seconds:.0f}초", flush=True)
        if not ok:
            failed.append(name)
            print(output, flush=True)

    with ThreadPoolExecutor(jobs) as pool:
        for result in pool.map(run, [n for n in names if n not in ALONE]):
            report(result)
    for name in ALONE:
        if name in names:
            report(run(name))
    print(f"파일 {len(names)}개, 시험 {total}개 (건너뜀 {skips}), {time.monotonic() - start:.0f}초." + (f" 실패: {', '.join(failed)}" if failed else " 모두 통과"))
    return 1 if failed or not names else 0


if __name__ == "__main__":
    sys.exit(main())
