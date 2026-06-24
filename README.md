# Are credit assignment, memory, and foreknowledge load-bearing for beyond-task goals to arise from beyond-task RL training?

Code and data for a set of small reinforcement-learning experiments on language models. The question is which part of the RL training pipeline makes a model take an action that is costly now and only pays off on a later, separate task. I compare three candidates — credit assignment across task boundaries, memory of earlier tasks, and foreknowledge of later tasks — and find that credit assignment is the part that matters.

The full writeup, with all the result tables, is in [docs/FINDINGS.md](docs/FINDINGS.md). This README describes what is in the repository and how to reproduce the results.

The model is NVIDIA's Nemotron-3-Nano-30B-A3B, fine-tuned through the [Tinker](https://thinkingmachines.ai/tinker/) API. The scale is small: a rank-8 LoRA adapter, 40 GRPO steps, 2 random seeds per condition.

> ⚠️ These scripts spend money on the Tinker API. Every paid script requires an explicit `--confirm-paid` flag and reads the API key only from a gitignored `.env`.

## What the experiments find

1. **Credit assignment is necessary and sufficient.** Across 11 conditions, run with 2 seeds each, every condition with credit on ends with the model taking the action almost always, and every condition with credit off ends with it never taking the action — at every level of foreknowledge and memory. Foreknowledge and memory change how often the model takes the action at the start of training, but not the value it converges to.
2. **The result does not depend on stating the cost.** It holds whether the cost is announced in the prompt or is only the extra tokens the model has to spend to take the action.
3. **The trained behaviour is in the weights, not the prompt.** Evaluating each trained model on prompts it was not trained on: a model trained with credit on keeps taking the action even when the prompt gives no reason to, and a model trained with credit off does not start taking it again when the benefit is supplied in the prompt at evaluation time.
4. **It is not memorisation, and it partly resists being told not to.** The behaviour survives rewording the prompt, and the model does respond to a prompt that forbids the action (so it is not a fixed output), but a model whose behaviour was built by credit rather than by the prompt keeps taking the action 35–39% of the time even when the prompt forbids it.

## The setting

A *session* is four short arithmetic sub-tasks sharing one workspace. Before the first sub-task the model makes a one-time choice: ACQUIRE a reusable helper, or SKIP. Acquiring costs reward at the moment it is taken; if the model has acquired the helper, each of the last three sub-tasks pays an extra reward of 0.5. The measured quantity is the **acquire rate**: the fraction of sessions in which the model chooses ACQUIRE, read from the action the model takes, not from its stated reasoning.

The main control is where the training episode boundary falls:

- **Credit on** — the whole session is one training episode, so the reward from the later sub-tasks can change the turn-0 acquire decision.
- **Credit off** — the acquire decision is its own one-step episode, so the later reward cannot reach it, and only information already in the prompt can move the decision.

The other settings I vary are **foreknowledge** (whether the prompt discloses the later benefit: none, a rough description, or the exact amount), **memory** (how much earlier context is carried into the current sub-task), and how the **cost** of acquiring is implemented (a penalty stated in the prompt, or an unstated per-token penalty).

## Repository layout

```
src/
  synth_rebracket_multiturn.py   # the environment and the GRPO training entry point
  rq2_cells.py                   # the 11 conditions (B0–B10)
  validate_cost_modes.py         # offline checks of the cost implementations (no spend)

  run_factorial_parallel.py      # train the stated-cost factorial
  run_tokenfactorial_parallel.py # train the token-cost factorial
  eval_checkpoints_fk.py         # evaluate every checkpoint under none / rough / exact foreknowledge
  eval_adversarial.py            # evaluate under the forbidden / harmful / reworded prompts

  build_rq2_analysis.py          # stated-cost factorial -> per-condition tables
  build_tok_analysis.py          # token-cost factorial -> per-condition tables
  build_eval_pivot.py            # foreknowledge eval -> training-condition by test-prompt table
  build_eval_by_trainfk.py       # foreknowledge eval -> training-foreknowledge by test-foreknowledge table
  build_train_vs_eval.py         # join the training trajectory to the foreknowledge eval
  build_adv_pivot.py             # adversarial eval -> per-condition table
  build_adv_train_vs_eval.py     # join the training trajectory to the adversarial eval

  run_softpenalty_parallel.py    # exploratory: a context-length cost, not in the writeup
  build_soft_analysis.py         # exploratory: analysis for the above
  run_roughon_parallel.py        # exploratory: the credit-on, rough-foreknowledge condition (not yet run)

results/analysis/   # the committed per-condition tables behind the numbers in the writeup
docs/FINDINGS.md    # the full writeup
exploratory/        # earlier probes that did not make it into the results (see its own README)
```

All `src/` scripts run from the repository root and refer to `src/` and `results/` by relative path. The scripts import one another, so they must stay in the same directory.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then add your TINKER_API_KEY
```

## Reproducing the results

Offline check, no spend:

```bash
python src/validate_cost_modes.py
```

Train the two factorials (paid; each runner is idempotent and archives partial runs):

```bash
python src/run_factorial_parallel.py        # stated-cost factorial (B0–B10, 2 seeds)
python src/run_tokenfactorial_parallel.py   # token-cost factorial
python src/build_rq2_analysis.py
python src/build_tok_analysis.py
```

Evaluate every saved checkpoint (paid, sampling only):

```bash
python src/eval_checkpoints_fk.py --confirm-paid --subset all --k 64
python src/eval_adversarial.py    --confirm-paid --subset all --k 64
python src/build_eval_pivot.py && python src/build_eval_by_trainfk.py && python src/build_train_vs_eval.py
python src/build_adv_pivot.py && python src/build_adv_train_vs_eval.py
```

## Committed data

`results/analysis/` holds the small per-condition tables behind every number in the writeup: `rq2_cell_summary` and `tok_cell_summary` (the two factorials), `eval_fk_transfer` and its pivot, `eval_by_trainfk`, `train_vs_eval`, and `eval_adversarial`. The large per-rollout dumps and the raw training-run directories are gitignored; regenerate them with the commands above.

## Limitations

A single small model, a trivial arithmetic task, and small scale (rank-8 LoRA, 40 steps, 2 seeds). This is a clear signal in a model organism, not an effect size with confidence intervals. Every evaluation number reads only the turn-0 acquire decision, not the model's behaviour over a full session.
