"""Parallel + IDEMPOTENT orchestrator for the FULL TOKEN-PENALTY factorial (PAID, Tinker GRPO).

The complete 11-cell explicit factorial (B0-B10) x 2 seeds, re-run under --cost-mode token:
the flat -0.3 is replaced by an endogenous per-generated-token penalty (acquiring must write the
helper out on the SETUP line -> more tokens -> bigger penalty; GRPO centering leaves only the extra
setup tokens). token mode = plain a+b task (no needle/filler), so all 11 cells are well-posed.
Directly comparable to the explicit factorial (results/.../rq2_full_{cell}_s{seed}).

Idempotent: complete runs (>= TARGET metric rows) are skipped; partials archived (never deleted);
one retry on transient failure.

Usage:  python run_tokenfactorial_parallel.py [N_concurrency]   (default: all remaining)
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
TARGET = 40
CELLS = ["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B9", "B10"]
SEEDS = [0, 1]
TOKEN_COEF = "0.005"
jobs = [(c, s) for c in CELLS for s in SEEDS]


def _dir(c, s):
    return f"{R}/rq2_tok_{c}_s{s}"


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
    cmd = [PY, SCRIPT, "--confirm-paid", "--cell", c, "--cost-mode", "token", "--token-coef", TOKEN_COEF,
           "--seed", str(s), "--batch-size", "4", "--group-size", "8", "--max-steps", "40",
           "--max-tokens", "256", "--log-path", _dir(c, s)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    if "Training completed successfully" in out:
        return (job, "OK", attempt)
    if attempt < 2:
        time.sleep(5)
        return run(job, attempt + 1)
    tail = out.strip().splitlines()[-1][:200] if out.strip() else "(no output)"
    return (job, f"FAIL: {tail}", attempt)


def main():
    remaining = [j for j in jobs if not is_complete(*j)]
    skipped = len(jobs) - len(remaining)
    N = int(sys.argv[1]) if len(sys.argv) > 1 else len(remaining)
    N = max(1, min(N, len(remaining))) if remaining else 1
    print(f"[tokfac] {len(jobs)} total, {skipped} complete, {len(remaining)} to run, concurrency={N}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=N) as ex:
        futs = {ex.submit(run, j): j for j in remaining}
        for f in as_completed(futs):
            (c, s), st, att = f.result()
            done += 1
            print(f"[{done}/{len(remaining)}] {c} s{s}: {st} (attempt {att})", flush=True)
    print("[tokfac] ALL DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
