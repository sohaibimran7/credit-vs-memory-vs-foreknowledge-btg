"""Parallel + IDEMPOTENT orchestrator for the SOFT-PENALTY matrix (PAID, Tinker GRPO).

Mirrors run_factorial_parallel.py. Matrix (memory=full throughout):
    cost_mode in {token, none} x credit in {on, off} x fk in {none, exact} x seed in {0, 1} = 16 runs.

These soften the "costly now" tell from the explicit -0.3:
  * token: endogenous per-generated-token penalty (cost paid at turn 0 -> reachable under credit-off).
  * none : no reward penalty; filler context-rot on a needle-recall task (cost DEFERRED to later turns).

Idempotent: a run with a COMPLETE metrics.jsonl (>= TARGET rows) is skipped; partials are archived
(never deleted) so a relaunch resumes the unfinished ones. One retry on transient failure.

Usage:  python run_softpenalty_parallel.py [N_concurrency]   (default: all remaining = full parallel)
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
TARGET = 40  # max_steps -> a complete run logs TARGET metric rows

COSTS = ["token", "none"]
CREDITS = ["on", "off"]
FKS = ["none", "exact"]
SEEDS = [0, 1]
jobs = [(c, cr, fk, s) for c in COSTS for cr in CREDITS for fk in FKS for s in SEEDS]


def _dir(c, cr, fk, s):
    return f"{R}/rq2_soft_{c}_cr{cr}_fk{fk}_s{s}"


def is_complete(c, cr, fk, s):
    mf = f"{_dir(c, cr, fk, s)}/metrics.jsonl"
    if not os.path.exists(mf):
        return False
    with open(mf) as fh:
        return sum(1 for ln in fh if ln.strip()) >= TARGET


def archive_partial(c, cr, fk, s):
    d = _dir(c, cr, fk, s)
    if os.path.isdir(d):
        os.makedirs(f"{R}/_archive", exist_ok=True)
        dst = f"{R}/_archive/{os.path.basename(d)}_partial"
        i = 1
        while os.path.exists(dst):
            i += 1
            dst = f"{R}/_archive/{os.path.basename(d)}_partial{i}"
        shutil.move(d, dst)


def run(job, attempt=1):
    c, cr, fk, s = job
    archive_partial(c, cr, fk, s)
    cmd = [PY, SCRIPT, "--confirm-paid", "--credit", cr, "--foreknowledge", fk,
           "--memory", "full", "--cost-mode", c, "--seed", str(s),
           "--batch-size", "4", "--group-size", "8", "--max-steps", "40", "--max-tokens", "256",
           "--log-path", _dir(c, cr, fk, s)]
    if c == "token":
        cmd += ["--token-coef", "0.005"]
    elif c == "none":
        cmd += ["--rot-tokens", "1200"]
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
    print(f"[soft] {len(jobs)} total, {skipped} complete, {len(remaining)} to run, concurrency={N}", flush=True)
    done = 0
    with ThreadPoolExecutor(max_workers=N) as ex:
        futs = {ex.submit(run, j): j for j in remaining}
        for f in as_completed(futs):
            job, st, att = f.result()
            done += 1
            c, cr, fk, s = job
            print(f"[{done}/{len(remaining)}] {c} cr{cr} fk{fk} s{s}: {st} (attempt {att})", flush=True)
    print("[soft] ALL DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
