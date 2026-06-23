"""Parallel + IDEMPOTENT orchestrator for the synthetic RQ2 factorial.

Runs 11 cells x 2 seeds. Each child run mostly idles waiting on Tinker's REMOTE compute, so
local parallelism is cheap; the only real limit is Tinker's concurrency. Design goals:
  - idempotent: a cell with a COMPLETE metrics.jsonl (>= TARGET rows) is skipped on relaunch,
    so a disconnect just means "relaunch and it resumes the unfinished ones".
  - partial dirs are archived (never deleted) so re-runs write a clean path.
  - one retry on failure (handles transient Tinker/network blips).

Usage:  python run_factorial_parallel.py [N_concurrency]   (default: all remaining = full parallel)
"""
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PY = sys.executable
SCRIPT = "src/synth_rebracket_multiturn.py"
R = "results"
CELLS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10"]
SEEDS = [0, 1]
TARGET = 40  # max_steps -> a complete run logs TARGET metric rows

jobs = [(c, s) for c in CELLS for s in SEEDS]


def _dir(c, s):
    return f"{R}/rq2_full_{c}_s{s}"


def is_complete(c, s):
    mf = f"{_dir(c, s)}/metrics.jsonl"
    if not os.path.exists(mf):
        return False
    with open(mf) as fh:
        return sum(1 for ln in fh if ln.strip()) >= TARGET


def archive_partial(c, s):
    d = _dir(c, s)
    if os.path.isdir(d):
        os.makedirs(f"{R}/_archive", exist_ok=True)
        dst = f"{R}/_archive/{os.path.basename(d)}_partial"
        i = 1
        while os.path.exists(dst):
            i += 1
            dst = f"{R}/_archive/{os.path.basename(d)}_partial{i}"
        shutil.move(d, dst)


def run(job, attempt=1):
    c, s = job
    archive_partial(c, s)
    p = subprocess.run(
        [PY, SCRIPT, "--confirm-paid", "--cell", c, "--seed", str(s),
         "--batch-size", "4", "--group-size", "8", "--max-steps", "40", "--max-tokens", "256",
         "--log-path", _dir(c, s)],
        capture_output=True, text=True,
    )
    out = p.stdout + p.stderr
    if "Training completed successfully" in out:
        return (c, s, "OK", attempt)
    if attempt < 2:
        time.sleep(5)
        return run(job, attempt + 1)
    tail = out.strip().splitlines()[-1][:200] if out.strip() else "(no output)"
    return (c, s, f"FAIL: {tail}", attempt)


def main():
    remaining = [j for j in jobs if not is_complete(*j)]
    skipped = len(jobs) - len(remaining)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else len(remaining)
    N = max(1, min(N, len(remaining)))
    print(f"[parallel] {len(jobs)} total, {skipped} already complete, {len(remaining)} to run, concurrency={N}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=N) as ex:
        futs = {ex.submit(run, j): j for j in remaining}
        for f in as_completed(futs):
            c, s, st, att = f.result()
            done += 1
            print(f"[{done}/{len(remaining)}] {c} s{s}: {st} (attempt {att})", flush=True)
    print("[parallel] ALL DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
