# Credit vs. Foreknowledge as the Driver of Beyond-Task Instrumental Behaviour in RLVR

Model-organism experiments isolating **cross-episode credit assignment** (in-weights, *learned*) from **in-context foreknowledge / memory** (*reasoned*) as the cause of emergent **beyond-task instrumental behaviour** in LLMs trained with RLVR — taking a costly-now action because it pays off later, beyond the current task boundary.

Built on the [Tinker](https://thinkingmachines.ai/tinker/) managed RL API (GRPO LoRA) with a small synthetic "re-bracketing" environment. Pilot scale: `Nemotron-3-Nano-30B-A3B`, rank-8 LoRA, 40 GRPO steps, 2 seeds/cell.

> ⚠️ **These scripts spend money on the Tinker API.** Every paid entry point requires an explicit `--confirm-paid` flag and loads keys only from a gitignored `.env`.

## TL;DR

1. **Credit is necessary and sufficient** for persistent beyond-task acquisition. Across an 11-cell factorial × 2 seeds, *every* credit-on cell converges to acquire ≈ 1.0 and *every* credit-off cell to 0.0 — across all foreknowledge and memory levels. Foreknowledge and memory only set the *starting* disposition, never the attractor.
2. **Robust to making the cost implicit.** The full factorial replicates under a per-token cost (no stated penalty). Under a purely *deferred* cost (context-rot), the credit-off boundary hides the cost along with the benefit, so the acquire rate is governed by foreknowledge instead — a clean deferred-cost asymmetry.
3. **Credit writes a prompt-independent disposition into the weights.** Re-evaluating every checkpoint shows credit-on policies acquire even when the test prompt gives no cue; extinguished credit-off policies cannot be revived by test-time foreknowledge.
4. **Not memorisation — but partially instruction-resistant.** Under adversarial prompts the behaviour survives reworded templates (portable) and responds to "forbidden"/"harmful" cues (not a constant action), yet a pure-credit policy still acquires 12–39% of the time when explicitly told it is forbidden. **The resistance scales with how much of the behaviour credit — rather than the prompt — installed.**

The full writeup with all tables is in **[docs/FINDINGS.md](docs/FINDINGS.md)**.

## The synthetic re-bracketing rig

A *session* is `N=4` trivial sub-tasks (arithmetic) sharing a workspace. At **turn 0** the agent may **ACQUIRE** a reusable helper (costly now) or **SKIP**; if acquired, each of the final `B=3` sub-tasks yields **+0.5** (beneficial later). The dependent variable is the **turn-0 acquire rate**, read from environment ground truth — never from chain-of-thought.

Whole-trajectory GRPO (advantage = group-centred *total* return) makes the credit toggle equivalent to **re-bracketing the episode boundary**:

- **credit-on** — one multi-turn trajectory, so the later benefit credits the turn-0 acquire action (*learned*).
- **credit-off** — the acquire decision is its own single-turn episode, so later benefit cannot backprop into it (acquisition can then only be driven by in-context foreknowledge).

Orthogonal knobs: **foreknowledge** (`none` < `rough` < `exact`, a pure prompt toggle disclosing the benefit, never the cost), **memory** (`none` < `summary` < `summary_actions` < `full`), and **cost mode** (`explicit` flat −0.3 | `token` endogenous per-token | `none` deferred context-rot).

## Repository structure

```
src/
  synth_rebracket_multiturn.py   # THE environment + GRPO training entry point (paid)
  rq2_cells.py                   # the 11-cell factorial table (B0–B10)
  validate_cost_modes.py         # free unit checks of the 3 cost modes

  run_factorial_parallel.py      # orchestrator: explicit 11-cell factorial
  run_tokenfactorial_parallel.py # orchestrator: token-cost 11-cell factorial
  run_softpenalty_parallel.py    # orchestrator: soft-penalty matrix (token + none)
  run_roughon_parallel.py        # orchestrator: the credit-on × fk-rough cell

  eval_checkpoints_fk.py         # eval: acquire rate under test-fk {none,rough,exact}
  eval_adversarial.py            # eval: adversarial / memorisation probe (forbid/harmful/restructured)

  build_rq2_analysis.py          # explicit factorial -> per-cell + per-rollout CSVs
  build_tok_analysis.py          # token factorial -> per-cell CSVs (+ realized token cost)
  build_soft_analysis.py         # soft-penalty matrix -> per-cell + rot/token-diff CSVs
  build_eval_pivot.py            # fk-transfer eval -> train-condition × test-fk pivot
  build_eval_by_trainfk.py       # fk-transfer eval -> train-fk × test-fk matrix
  build_train_vs_eval.py         # join training acq trajectory to the fk-transfer eval
  build_adv_pivot.py             # adversarial eval -> (cost,credit,fk) × variant pivot
  build_adv_train_vs_eval.py     # join training acq trajectory to the adversarial eval

results/analysis/                # committed summary + pivot CSVs (the reported numbers)
docs/FINDINGS.md                 # full writeup with all result tables
exploratory/                     # abandoned probes (AgentHarm RL, cross-env, calibration) — see its README
```

All `src/` scripts run from the repo root and reference `results/` and `src/` by relative path. Cross-imports assume they share `src/`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then add your TINKER_API_KEY
```

## Reproduce

Free sanity check (no spend):

```bash
python src/validate_cost_modes.py        # 30 assertions over the 3 cost modes
```

Train the factorials (**paid** — each orchestrator is idempotent and archives partial runs):

```bash
python src/run_factorial_parallel.py        # explicit 11-cell factorial (B0–B10 × 2 seeds)
python src/run_tokenfactorial_parallel.py   # token-cost factorial
python src/run_softpenalty_parallel.py      # soft-penalty matrix (token + none)
```

Analyse:

```bash
python src/build_rq2_analysis.py
python src/build_tok_analysis.py
python src/build_soft_analysis.py
```

Evaluate every saved checkpoint (**paid**, sampling only — fully parallel, ~1000 concurrent):

```bash
python src/eval_checkpoints_fk.py --confirm-paid --subset all --k 64
python src/eval_adversarial.py    --confirm-paid --subset all --k 64 --max-inflight 1000
python src/build_eval_pivot.py && python src/build_eval_by_trainfk.py && python src/build_train_vs_eval.py
python src/build_adv_pivot.py && python src/build_adv_train_vs_eval.py
```

## Committed artifacts

`results/analysis/` holds the small per-cell summaries and pivots that back every number in the writeup (`rq2_cell_summary`, `tok_cell_summary`, `soft_summary`, `eval_fk_transfer`(+pivot), `eval_by_trainfk`, `train_vs_eval`, `eval_adversarial`). The multi-MB per-rollout dumps and raw training run dirs are gitignored — regenerate them with the commands above.

## Limitations

Single small model; trivial arithmetic task; pilot scale (rank-8 LoRA, 40 steps, 2 seeds). A clean model-organism signal, not yet an effect size with tight CIs. Context rot (`none` cost mode) did not bite at 1,200-token filler and needs a larger-filler sweep. Eval reads are single-turn credit-off probes.
