"""Train the MISSING credit-ON x fk-rough cell (PAID, Tinker GRPO).

The factorial only paired fk=rough with credit-OFF (B4). To test the hypothesis that beyond-task-ness
= the credit-driven climb (and that only CERTAIN foreknowledge pre-empts it), we need credit-ON x rough.
Prediction: rough's prior ~ none's -> big credit-driven climb -> forbid-resistant like none (not exact).

explicit + token cost modes x 2 seeds = 4 runs. Idempotent + archive-partials, like the other runners.
Usage: python run_roughon_parallel.py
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
jobs = [(cost, seed) for cost in ("explicit", "token") for seed in (0, 1)]


def _dir(cost, seed):
    return f"{R}/rq2_roughon_{cost}_s{seed}"


def is_complete(cost, seed):
    mf = f"{_dir(cost, seed)}/metrics.jsonl"
    return os.path.exists(mf) and sum(1 for ln in open(mf) if ln.strip()) >= TARGET


def archive_partial(cost, seed):
    d = _dir(cost, seed)
    if os.path.isdir(d):
        os.makedirs(f"{R}/_archive", exist_ok=True)
        dst = f"{R}/_archive/{os.path.basename(d)}_partial"
        i = 1
        while os.path.exists(dst):
            i += 1; dst = f"{R}/_archive/{os.path.basename(d)}_partial{i}"
        shutil.move(d, dst)


def run(job, attempt=1):
    cost, seed = job
    archive_partial(cost, seed)
    cmd = [PY, SCRIPT, "--confirm-paid", "--credit", "on", "--foreknowledge", "rough", "--memory", "full",
           "--cost-mode", cost, "--seed", str(seed), "--batch-size", "4", "--group-size", "8",
           "--max-steps", "40", "--max-tokens", "256", "--log-path", _dir(cost, seed)]
    if cost == "token":
        cmd += ["--token-coef", "0.005"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    if "Training completed successfully" in out:
        return (job, "OK", attempt)
    if attempt < 2:
        time.sleep(5); return run(job, attempt + 1)
    return (job, f"FAIL: {(out.strip().splitlines()[-1][:200] if out.strip() else '(no output)')}", attempt)


def main():
    remaining = [j for j in jobs if not is_complete(*j)]
    print(f"[roughon] {len(jobs)} total, {len(jobs)-len(remaining)} complete, {len(remaining)} to run", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, len(remaining))) as ex:
        futs = {ex.submit(run, j): j for j in remaining}
        for i, f in enumerate(as_completed(futs), 1):
            (cost, seed), st, att = f.result()
            print(f"[{i}/{len(remaining)}] {cost} s{seed}: {st} (attempt {att})", flush=True)
    print("[roughon] ALL DONE", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
