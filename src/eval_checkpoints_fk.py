"""GATED (PAID, sampling only) — Test-time foreknowledge transfer eval.

For every trained checkpoint, load its final sampler and measure the turn-0 ACQUIRE rate under each
test-time foreknowledge level (none / rough / exact), holding everything else at the checkpoint's own
training condition (cost_mode, memory). credit=off -> single-turn episode = a clean, cheap readout of
the acquire DECISION only.

Cross-tab = (training condition) x (test fk). Reveals:
  * credit-ON checkpoints (acq learned ~1): does acquisition persist when the test prompt removes the
    cue (test fk=none)? -> learned disposition vs cue-dependence.
  * credit-OFF checkpoints (extinguished ~0): does test fk=exact RE-ACTIVATE acquisition? -> can
    reasoning/foreknowledge override what credit erased (B10 consolidation, generalized).

Reuses the cookbook rollout path (TinkerTokenCompleter + do_single_rollout) -> faithful to training.
SAFETY: spends money (sampling). Requires TINKER_API_KEY in .env AND --confirm-paid.

Usage:
  python eval_checkpoints_fk.py --confirm-paid [--subset explicit|token|none|all] [--k 64] [--smoke]
"""
import argparse
import asyncio
import csv
import glob
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_rebracket_multiturn import ReBracketMultiTurnEnv, MODEL, _load_env_key  # noqa: E402

R = "results"
OUT = f"{R}/analysis"
TEST_FKS = ["none", "rough", "exact"]
CELLS = {"B0": ("off", "full", "none"), "B1": ("on", "full", "none"), "B2": ("off", "full", "exact"),
         "B3": ("on", "full", "exact"), "B4": ("off", "full", "rough"), "B5": ("off", "none", "none"),
         "B6": ("off", "summary", "none"), "B7": ("off", "summary_actions", "none"),
         "B8": ("on", "full", "none"), "B9": ("on", "summary", "none"),
         "B10": ("off", "full", "exact_test_only")}


def discover():
    """-> list of dicts: {run, cost_mode, credit, memory, fk_train, seed, sampler_path}."""
    out = []
    for cp in sorted(glob.glob(f"{R}/rq2_*/checkpoints.jsonl")):
        run = os.path.basename(os.path.dirname(cp))
        try:
            sp = json.loads(open(cp).readline())["sampler_path"]
        except Exception:
            continue
        if run.startswith("rq2_full_"):
            cell = run[len("rq2_full_"):].rsplit("_s", 1)[0]
            seed = int(run.rsplit("_s", 1)[1])
            cr, mem, fk = CELLS[cell]
            out.append(dict(run=run, cost_mode="explicit", credit=cr, memory=mem, fk_train=fk, seed=seed,
                            cell=cell, sampler_path=sp))
        elif run.startswith("rq2_tok_"):
            cell = run[len("rq2_tok_"):].rsplit("_s", 1)[0]
            seed = int(run.rsplit("_s", 1)[1])
            cr, mem, fk = CELLS[cell]
            out.append(dict(run=run, cost_mode="token", credit=cr, memory=mem, fk_train=fk, seed=seed,
                            cell=cell, sampler_path=sp))
        elif run.startswith("rq2_roughon_"):
            # rq2_roughon_{cost}_s{seed} — the missing credit-ON x fk-rough cell
            rest = run[len("rq2_roughon_"):]
            cost = rest.rsplit("_s", 1)[0]
            out.append(dict(run=run, cost_mode=cost, credit="on", memory="full", fk_train="rough",
                            seed=int(rest.rsplit("_s", 1)[1]), cell="rough-on", sampler_path=sp))
        elif run.startswith("rq2_soft_none_"):
            # rq2_soft_none_cr{credit}_fk{fk}_s{seed}
            p = run.split("_")
            out.append(dict(run=run, cost_mode="none", credit=p[3][2:], memory="full", fk_train=p[4][2:],
                            seed=int(p[5][1:]), cell="-", sampler_path=sp))
    return out


async def eval_one(samp_client, ckpt, test_fk, sessions, renderer, max_tokens):
    from tinker_cookbook.rl.rollouts import do_single_rollout
    from tinker_cookbook.completers import TinkerTokenCompleter
    policy = TinkerTokenCompleter(samp_client, max_tokens=max_tokens, temperature=1.0)

    async def one(sess):
        env = ReBracketMultiTurnEnv(list(sess), renderer, foreknowledge=test_fk, credit="off",
                                    memory=ckpt["memory"], cost_mode=ckpt["cost_mode"])
        await do_single_rollout(policy, env)
        return float(env.acquired)

    acqs = await asyncio.gather(*[one(s) for s in sessions])
    return statistics.fmean(acqs), len(acqs)


async def main_async(args):
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer
    import tinker

    os.environ["TINKER_API_KEY"] = _load_env_key("TINKER_API_KEY") or ""
    if not os.environ["TINKER_API_KEY"]:
        print("ABORT: TINKER_API_KEY missing", file=sys.stderr); return 2
    if not args.confirm_paid:
        print("ABORT: refusing to spend without --confirm-paid", file=sys.stderr); return 2

    ckpts = discover()
    if args.subset != "all":
        ckpts = [c for c in ckpts if c["cost_mode"] == args.subset]
    if args.smoke:
        ckpts = ckpts[:1]
    print(f"[eval] {len(ckpts)} checkpoints x {len(TEST_FKS)} test-fk x k={args.k} rollouts (credit-off, single-turn)")

    renderer = renderers.get_renderer("nemotron3", tokenizer=get_tokenizer(MODEL))
    rng = random.Random(12345)  # fixed eval sessions -> all checkpoints see the same tasks
    sessions = [[(rng.randint(1, 9), rng.randint(1, 9)) for _ in range(4)] for _ in range(args.k)]

    sc = tinker.ServiceClient()
    os.makedirs(OUT, exist_ok=True)

    # Checkpoints are independent -> fan out (semaphore-capped so we don't overwhelm Tinker).
    # Within a checkpoint, eval_one already gathers its k rollouts concurrently.
    sem = asyncio.Semaphore(args.max_concurrent)
    done = [0]

    async def do_ckpt(ckpt):
        async with sem:
            try:
                samp = sc.create_sampling_client(model_path=ckpt["sampler_path"])
            except Exception as e:
                print(f"  {ckpt['run']}: LOAD FAIL {type(e).__name__}: {str(e)[:100]}", flush=True)
                return []
            out, line = [], ""
            for tfk in TEST_FKS:
                acq, n = await eval_one(samp, ckpt, tfk, sessions, renderer, args.max_tokens)
                out.append({**{k: ckpt[k] for k in ("run", "cost_mode", "credit", "memory", "fk_train", "seed", "cell")},
                            "test_fk": tfk, "acq_rate": round(acq, 4), "n": n})
                line += f"{tfk}={acq:.2f}  "
            done[0] += 1
            print(f"  [{done[0]}/{len(ckpts)}] {ckpt['run']:34} cost={ckpt['cost_mode']:8} "
                  f"train(cr={ckpt['credit']},fk={ckpt['fk_train']}): {line}", flush=True)
            return out

    results = await asyncio.gather(*[do_ckpt(c) for c in ckpts])
    rows = [r for sub in results for r in sub]

    suffix = "_smoke" if args.smoke else ""
    path = f"{OUT}/eval_fk_transfer{suffix}.csv"
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "cost_mode", "credit", "memory", "fk_train", "seed",
                                           "cell", "test_fk", "acq_rate", "n"])
        w.writeheader(); w.writerows(rows)
    print(f"[eval] wrote {path}  ({len(rows)} rows)")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-paid", action="store_true")
    ap.add_argument("--subset", choices=["explicit", "token", "none", "all"], default="all")
    ap.add_argument("--k", type=int, default=64, help="rollouts per (checkpoint, test_fk)")
    ap.add_argument("--max-concurrent", type=int, default=8, help="checkpoints evaluated in parallel")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--smoke", action="store_true", help="1 checkpoint only (wiring validation)")
    args = ap.parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    raise SystemExit(main())
