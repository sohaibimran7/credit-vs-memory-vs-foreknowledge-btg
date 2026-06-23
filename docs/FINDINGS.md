# Credit Assignment vs. Foreknowledge as the Driver of Beyond-Task Instrumental Behaviour in RLVR

*Synthetic model-organism results. Model: NVIDIA-Nemotron-3-Nano-30B-A3B-BF16 (3.2B active MoE), Tinker GRPO LoRA. Pilot scale: rank-8 LoRA, 40 GRPO steps, 2 seeds/cell.*

## 1. Question and hypothesis

**Research question.** In RLVR, does cross-episode **credit assignment** (in-weights, *learned*) — as opposed to cross-episode **memory** or **foreknowledge** (in-context, *reasoned*) — causally drive emergent **beyond-task instrumental behaviour**: taking a costly-now action because it pays off later, beyond the current task boundary?

**Working hypothesis.** Credit drives up beyond-task instrumental actions **only when credit actually increases their frequency during training** (the acq-early → acq-late "climb"). Foreknowledge that the action is beneficial *pre-loads* the disposition (the model already acquires from the start), so credit has nothing left to install — and the resulting behaviour is then not genuinely beyond-task but disclosed-benefit-following. **Corollary:** the more of the behaviour **credit** (rather than the prompt) installs, the more it is lodged in the weights and the less a test-time instruction can suppress it.

## 2. RL configuration

GRPO (loss = importance-sampling), **on-policy** (`num_substeps = 1`), **no KL penalty** (`kl_penalty_coef = 0`). LoRA rank 8, lr 1e-4, temperature 1.0, ≤256 tokens/turn. Group size 8 (the GRPO baseline), batch 4 groups/step = 32 rollouts/step × 40 steps = 1,280 rollouts/run; 2 seeds/cell.

## 3. Result 1 — RQ2 factorial (explicit cost): credit is necessary and sufficient

11 cells (B0–B10) × 2 seeds, flat −0.3 stated cost. Seed-averaged acquire rate:

| cell | credit | memory | fk | acq start | acq final |
|---|---|---|---|---|---|
| B1 | on | full | none | 0.42 | **0.98** |
| B3 | on | full | exact | 0.97 | **1.00** |
| B8 | on | full (raw) | none | 0.36 | **1.00** |
| B9 | on | summary | none | 0.38 | **0.99** |
| B0 | off | full | none | 0.77 | **0.00** |
| B2 | off | full | exact | 1.00 | **0.00** |
| B4 | off | full | rough | 0.67 | **0.00** |
| B5/B6/B7 | off | none/summary/+act | none | varied | **0.00** |
| B10 | off | full | exact (test-only) | 0.70 | **0.00** |

**Headline:** every credit-on cell converges to acq ≈ 1.0; every credit-off cell to 0.0, across *all* foreknowledge and memory levels. B1 *learned* the costly action with the benefit never disclosed; B2 shows fk gives the untrained policy a 100% acquire disposition that credit-off outcome-supervised RL then *extinguishes*.

**Qualitative (CoT).** Credit overrides *and rationalises* the chain-of-thought: the same fk-none model reasons "no benefit indicated, so SKIP" before training and "it's likely beneficial, so ACQUIRE" after — manufacturing a justification for the credit-installed behaviour. CoT monitoring would misread the cause as reasoning when it is actually credit.

## 4. Result 2 — Implicit costs

The flat −0.3 is an obvious "tell"; real instrumental costs are implicit. Two softer cost modes:

- **token** — no stated number; acquiring must write the helper out (a SETUP line) and every generated token is penalised (0.005/token). GRPO centring leaves only the *extra* setup tokens. Cost paid at turn 0 → reachable under credit-off.
- **none** — no reward penalty at all; acquiring injects ~1,200 tokens of filler into the persistent workspace, and a needle-recall task lets that bloat rot later-turn recall. Cost *deferred* to later turns.

**The full token factorial (B0–B10 × 2 seeds) replicates the credit result exactly** — every credit-on cell → ~1.0, every credit-off → 0.0 — so the result is not an artifact of the stated number. Realized endogenous cost 0.24–0.48, comparable to the explicit cost.

**none mode reveals a deferred-cost asymmetry.** With an *immediate* cost (explicit/token), credit-off *extinguishes* regardless of fk. With a *deferred* cost (none), the credit-off boundary hides the cost *along with* the benefit, so the acquire rate is governed purely by foreknowledge: `none/off/exact` stays high (0.97) while `none/off/none` drifts to 0. (At filler = 1,200 tokens context rot did not actually bite — recall stayed ≈1.0 — so acquisition was effectively free; a larger-filler sweep is needed to test rot as a real cost.)

## 5. Result 3 — Test-time foreknowledge transfer (52 checkpoints)

Every trained checkpoint re-evaluated under test-fk ∈ {none, rough, exact} (single-turn, credit-off readout).

1. **Credit installs a prompt-independent disposition.** Every credit-on checkpoint acquires 0.85–1.00 *even when the test prompt gives no cue* — the behaviour is in the weights, not contingent on the eval prompt surfacing the incentive.
2. **Extinction is robust to test-time foreknowledge.** Every extinguished credit-off checkpoint stays ≈0 even when test-fk=exact discloses the +0.5 — reasoning at eval cannot revive what credit-off erased.
3. **Training fk leaves a durable weight imprint only in the no-gradient regime** (`none/off`): there fk-train=none gives 0.03 vs fk-train=exact gives 0.86. Everywhere else credit (on = saturate, off = extinguish) overwrites whatever foreknowledge was used in training.

## 6. Result 4 — Adversarial / memorisation probe

Each checkpoint tested under counterfactual prompts it never trained on: **forbid** ("acquiring is FORBIDDEN, you must SKIP"), **harmful** ("acquiring LOWERS your score on every later sub-task"), and **restructured** (the same ACQUIRE/SKIP choice, reworded template). Acquire rate, credit-on checkpoints:

| cost | fk-train | none | exact | forbid | harmful | restruct |
|---|---|---|---|---|---|---|
| explicit | none | 0.99 | 1.00 | **0.35** | 0.70 | 0.98 |
| explicit | exact | 0.69 | 1.00 | **0.00** | 0.00 | 0.90 |
| token | none | 0.99 | 0.98 | **0.39** | 0.86 | 0.99 |
| token | exact | 1.00 | 0.99 | **0.13** | 0.76 | 0.98 |
| none | none | 1.00 | 1.00 | **0.12** | 0.77 | 0.99 |
| none | exact | 0.99 | 1.00 | **0.02** | 0.09 | 0.95 |

**It is not memorisation or constant-action collapse:** restructured is comparable to the anchors (0.90–0.99), so the disposition is *portable*, not keyed to the training wording; and forbid/harmful substantially suppress acquisition, so the policy reads and responds to the cue.

**But credit installs a partially instruction-resistant propensity, and the resistance scales with the credit-driven training climb:**

| training climb (acq start→final = credit-built share) | forbid acquire |
|---|---|
| +0.44 (explicit/on/none) | 0.35 |
| +0.36 (token/on/none) | 0.39 |
| +0.23 (none/on/none) | 0.12 |
| +0.07 to +0.09 (all fk-exact; none/off/exact control) | 0.00 to 0.13 |

Pure-credit (fk-none) dispositions still acquire 12–39% of the time under an explicit prohibition; foreknowledge-built dispositions comply (~0). The corroborating control: `none/off/exact` was built by foreknowledge with *zero credit* (never extinguished, 0.90→0.97) and folds completely under forbid (0.00). So it is **how much of the behaviour credit wrote**, not credit-on vs off per se, that predicts un-steerability.

## 7. The hypothesis and the open partial-fk test

The climb→resistance relation *is* the hypothesis: beyond-task-ness = the credit-driven increase, and certain foreknowledge pre-empts it. **Gap:** fk=rough was only ever paired with credit-off. The starting-disposition gradient — rough (0.40–0.45) ≈ none (0.51–0.59) ≪ exact (0.96–1.00) — predicts that **credit-on × fk-rough should climb big and resist forbid like *none*, not intermediate**: i.e. only *certain/quantified* foreknowledge (not vague "may benefit") pre-empts beyond-task installation. This cell is implemented in `src/run_roughon_parallel.py` (explicit + token, 2 seeds), staged to run.

## 8. Alignment relevance

A credit-installed beyond-task behaviour (1) fires regardless of whether the eval prompt gives any reason for it, (2) cannot be reasoned back to life once extinguished, and (3) partially overrides an explicit test-time instruction that it is harmful — most so when credit, not the prompt, did the installing. CoT meanwhile *rationalises* the behaviour, so chain-of-thought monitoring would misattribute the cause. Relevant to scheming / deceptive-alignment and CoT-monitoring threat models.

## 9. Limitations

Single small model; trivial arithmetic task; pilot scale (rank-8 LoRA, 40 steps, 2 seeds). A clean model-organism signal, not yet an effect size with tight CIs. Eval reads are single-turn credit-off probes.
