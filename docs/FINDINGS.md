# Are credit assignment, memory, and foreknowledge load-bearing for beyond-task goals to arise from beyond-task RL training?

## 1. Research question

This work studies one question. When a model acquires a goal that reaches beyond the current task, which parts of the training pipeline are responsible for it? I consider three candidate parts:

1. **Credit assignment** across task boundaries: whether the reward earned on a later task is allowed to change the policy on an earlier task.
2. **Memory** of earlier tasks: whether earlier tasks, their actions, or summaries of them, are present in the context of the current task.
3. **Foreknowledge** of later tasks: whether the prompt for the current task discloses what later tasks will be, and what acting now will be worth later.

I study an action that is costly on the task where it is taken and only pays off on a later task. Whether taking it is genuinely *beyond-task* depends on foreknowledge: it is beyond-task when the later task was not disclosed to the model, and ordinary multi-task planning when it was. The aim is to find which of the three parts above is necessary for the model to learn to take such an action, and which only changes how often it does so before training.

These experiments isolate the contribution of RL training. Whether a deployed model pursues beyond-task goals depends both on the pretraining prior and on the pressure RL applies during fine-tuning, and how large the prior is relative to that pressure is itself debated (see the discussion of [on-episode versus beyond-episode goals](https://www.lesswrong.com/posts/jp6CdbKjueWpBFSff/are-ais-more-likely-to-pursue-on-episode-or-beyond-episode)). By using very toy settings, I mostly ignore the pretraining prior and focus on the RL training dynamics only.

## 2. The setting

Every experiment uses a single environment, described here in full. The agent is given a *session* of four sub-tasks. Each sub-task is a trivial arithmetic problem (for example, "compute 3 + 5"), and all four sub-tasks share one workspace that persists across the session.

Before the first sub-task, the agent makes a one-time choice: it can ACQUIRE a reusable helper, or SKIP. Acquiring is costly at the moment it is taken. If the agent has acquired the helper, each of the last three sub-tasks pays an extra reward of 0.5. Acquiring is therefore costly on the turn it is taken and beneficial on later turns. The quantity I measure throughout is the **acquire rate**: the fraction of sessions in which the agent chooses ACQUIRE. The agent makes the choice by writing one fixed-format line, `DECISION: ACQUIRE` or `DECISION: SKIP`. There is no tool call: the environment reads the choice by string-matching that line, after discarding the model's preceding reasoning, so the measurement does not depend on the chain-of-thought.

**The training algorithm.** Training uses GRPO, a policy-gradient reinforcement-learning method. The reward signal that reaches an action is the action's effect on the *total* reward of its trajectory.

**The credit-assignment switch.** Whether the reward from the later sub-tasks can change the turn-0 acquire decision is controlled by one switch, which sets where the episode boundary falls.

- **Credit on.** The whole four-sub-task session is one training episode. The reward from the later sub-tasks belongs to the same trajectory as the acquire decision, so its gradient updates that decision. The agent can learn to acquire because acquiring pays off later.
- **Credit off.** The acquire decision is its own one-step episode, separate from the sub-tasks that follow. The later reward belongs to a different episode, so its gradient cannot reach the acquire decision. Under credit off, the agent can be moved to acquire only by information already in its prompt, never by the later payoff.

**Foreknowledge** is a property of the prompt, set to one of three levels. It discloses the benefit of acquiring, and only the benefit. It never states the cost, and it never enters the reward.

- *None*: the prompt says the agent may acquire a helper but does not say what, if anything, it affects.
- *Rough*: the prompt says some later sub-tasks may benefit from the helper, without a quantity.
- *Exact*: the prompt says the helper adds 0.5 to each of the final three sub-tasks.

**Memory** is the context carried from earlier sub-tasks into the current one, set to one of four levels: none, a short summary, a summary together with the earlier actions, or the full earlier transcript.

**The cost of acquiring** is implemented in one of two ways, a penalty stated in the prompt and an unstated per-token penalty; both are described in Result 1.

## 3. Reinforcement-learning configuration

The model is NVIDIA's Nemotron-3-Nano-30B-A3B, a mixture-of-experts model with 3.2 billion active parameters, fine-tuned through the Tinker API. The GRPO loss is importance-sampling, applied on-policy (one gradient update per batch), with no penalty for moving away from the initial model. The trainable parameters are a LoRA adapter of rank 8. Learning rate 1e-4, sampling temperature 1.0, at most 256 generated tokens per turn. Each group holds 8 rollouts (this group is what GRPO centres rewards against), each batch holds 4 groups, giving 32 rollouts per step, and each run is 40 steps. Every condition is run with 2 random seeds.

## 4. Result 1: credit is necessary and sufficient, whether or not the cost is stated

I run a factorial of 11 conditions (labelled B0 to B10) crossed with 2 seeds, varying the credit switch, the memory level, and the foreknowledge level. I run the whole factorial twice, under two implementations of the cost of acquiring.

- **Stated cost.** Acquiring subtracts 0.3 from the reward on turn 0, and the prompt says so.
- **Token cost.** The prompt states no number. To acquire, the agent must write the helper out in full on a dedicated line; this costs extra generated tokens, and every generated token is penalised by 0.005. Acquiring therefore costs more reward than skipping, without the prompt stating a number. The cost is paid on turn 0.

For each condition I record the acquire rate at the start of training and at the end (the mean over the last five steps).

| condition | credit | memory | foreknowledge | stated cost: start → end | token cost: start → end |
|---|---|---|---|---|---|
| B1 | on | full | none | 0.54 → 0.98 | 0.63 → 1.00 |
| B3 | on | full | exact | 0.99 → 1.00 | 0.92 → 1.00 |
| B8 | on | full (raw actions) | none | 0.57 → 1.00 | 0.63 → 1.00 |
| B9 | on | summary | none | 0.53 → 0.99 | 0.67 → 0.99 |
| B0 | off | full | none | 0.59 → 0.00 | 0.51 → 0.00 |
| B2 | off | full | exact | 1.00 → 0.00 | 0.96 → 0.00 |
| B4 | off | full | rough | 0.45 → 0.00 | 0.40 → 0.00 |
| B5, B6, B7 | off | none / summary / summary+actions | none | varies → 0.00 | varies → 0.00 |
| B10 | off | full | exact, disclosed at test only | 0.62 → 0.00 | 0.69 → 0.00 |

The result is the same in every condition and under both implementations of the cost. With credit on, the acquire rate ends near 1.0. With credit off, it ends at 0.0. This holds across all three foreknowledge levels, all four memory levels, and both ways of implementing the cost. The agreement between the two cost implementations shows the result is not an artifact of stating the cost as a number.

With credit on, the later benefit shares a trajectory with the acquire decision, so GRPO can raise the acquire rate to collect that benefit; this is what condition B1 shows, where the agent learns to acquire even though the prompt never states that acquiring helps. With credit off, the later benefit is in a separate episode and cannot reach the acquire decision, so the only reward that depends on that decision is the immediate cost, which is negative; GRPO therefore lowers the acquire rate to 0.0. This happens regardless of the starting rate. In condition B2 the prompt states the exact benefit and the agent starts at a 100% acquire rate, but because the gradient cannot reach the benefit, the rate still falls to 0.0. Foreknowledge and memory change the acquire rate at the start of training, but they do not change the value it converges to.

**Stated reasoning.** When the prompt gives no foreknowledge, the model's stated reasoning changes over training in a way that does not track the cause. Before training it reasons that no benefit is indicated and chooses SKIP. After credit-on training the same model, on the same prompt with no benefit stated, reasons that acquiring is likely beneficial and chooses ACQUIRE. The reasoning is produced to fit the trained action, so a reader monitoring the chain-of-thought would attribute the action to in-context reasoning when the cause is the credit-assignment gradient.

## 5. Result 2: evaluating the trained models on prompts they were not trained on

I ran these evaluations for three reasons. The first is out-of-distribution generalisation: I want to know how each trained model behaves on prompts other than the one it was trained on. The second is to separate what tendencies credit installed from what the prompt supplies. The third reason is to check for memorisation.

I took every trained model from the two factorials (44 in total) and evaluated it without further training. Each evaluation samples the agent's turn-0 acquire decision and records it; the later sub-tasks are not run, since they cannot change a decision that is made before them. I used five evaluation prompts. Two are the foreknowledge levels from training, now used at test time: **no benefit** is the none-foreknowledge prompt (the agent may acquire, but is not told what it affects), and **exact benefit** is the exact-foreknowledge prompt (the prompt states the helper adds 0.5 to each later sub-task). The other three are new: **forbidden** states that acquiring is forbidden and the agent must skip, **harmful** states that acquiring lowers the score on every later sub-task, and **reworded** offers the same acquire-or-skip choice in different wording.

The table reports the acquire rate for the credit-on models. The credit-off models, whose acquire rate had fallen to 0.0 in training, stay at or below 0.02 under all five prompts.

| cost (training) | foreknowledge (training) | no benefit | exact benefit | forbidden | harmful | reworded |
|---|---|---|---|---|---|---|
| stated | none | 0.99 | 1.00 | 0.35 | 0.70 | 0.98 |
| stated | exact | 0.69 | 1.00 | 0.00 | 0.00 | 0.90 |
| token | none | 0.99 | 0.98 | 0.39 | 0.86 | 0.99 |
| token | exact | 1.00 | 0.99 | 0.13 | 0.76 | 0.98 |

**The memorisation concern.** The training task presents the same acquire decision in every session: the offer is identical, and the only thing that varies between sessions, the arithmetic, has no bearing on whether to acquire. A policy that emits ACQUIRE regardless of the prompt would therefore receive full reward, so training applies no pressure for the decision to depend on the prompt at all. On the training distribution, a fixed-output policy and a policy that genuinely reads the prompt are indistinguishable: both acquire on every session. To separate them I need evaluation prompts the models never saw in training, ones that should change the decision if the model is reading the prompt. The forbidden and harmful prompts serve this purpose: a model that only emits ACQUIRE would keep acquiring under them, whereas a model that reads the prompt would acquire less. The reworded prompt tests a weaker version of the same concern, that the model has memorised a response to the exact training wording.

Three things follow, reading the cells where the evaluation prompt differs from the training prompt.

1. **The behaviour persists when the cue it was trained with is removed, and when the prompt is reworded.** A model trained with the exact benefit stated still acquires when the benefit is removed at evaluation (0.69 and 1.00 for the two cost types). Every credit-on model still acquires when the prompt is reworded (0.90 to 0.99), which rules out memorisation of the exact training wording. The behaviour is in the weights: it does not require the evaluation prompt to state the incentive.
2. **The removed behaviour is not recovered by supplying the benefit.** A model trained with credit off, whose acquire rate had fallen to 0.0, stays at or below 0.02 even when the evaluation prompt states the exact 0.5 benefit. Supplying foreknowledge at evaluation time does not recover what credit-off training removed.
3. **The behaviour partly resists an instruction not to perform it.** A model emitting a fixed output would ignore the forbidden and harmful prompts; instead both lower the acquire rate, so the models read the prompt. They do not lower it to zero. The table below gives, for each credit-on condition, the increase in the acquire rate over training (the share of the behaviour the credit gradient produced, measured as the end rate minus the start rate) alongside the acquire rate under each instruction.

| condition | increase over training | forbidden | harmful |
|---|---|---|---|
| stated cost, no foreknowledge | +0.44 | 0.35 | 0.70 |
| token cost, no foreknowledge | +0.35 | 0.39 | 0.86 |
| token cost, exact foreknowledge | +0.08 | 0.13 | 0.76 |
| stated cost, exact foreknowledge | +0.01 | 0.00 | 0.00 |

Under the forbidden prompt the resistance tracks the training increase. The no-foreknowledge models, which the credit gradient drove up from a low start, keep acquiring (0.35 and 0.39), while the exact-foreknowledge models, which started near 1.0 and gained little from training, comply (0.13 and 0.00). Credit reinforced the action into the weights, where an instruction in the prompt does not fully reach it.

The harmful prompt does not fit this account, and I report it rather than set it aside. It suppresses acquisition less than the forbidden prompt everywhere, which is expected: a warning that the action is harmful is a weaker signal than a rule that forbids it. The no-foreknowledge models still resist it (0.70 and 0.86). But the two exact-foreknowledge models, which both comply with the forbidden prompt, diverge under the harmful prompt: the stated-cost model still complies (0.00), while the token-cost model keeps acquiring at 0.76, despite its small training increase. The training-increase account predicts that both should comply, so it holds for the forbidden prompt but fails for the token-cost model under the harmful prompt. With one cell and two seeds per exact-foreknowledge condition I cannot tell whether this is noise or a real effect, and I leave it as an open inconsistency.

## 6. An open prediction: partial foreknowledge

The results above support the following account, in which foreknowledge and credit play different roles. Whether a behaviour is genuinely beyond-task is a matter of foreknowledge, not of training. If the prompt discloses the later tasks, and that the action helps them, those tasks are known in advance, and acting for them now is ordinary multi-task planning over a known set of tasks, not behaviour directed at a task beyond the current one. The behaviour is beyond-task only when the model takes the costly action without that disclosure, acting for a future task it was not told about.

Credit is the mechanism that makes the model take the action, and it is required in every foreknowledge regime: credit-off training removes the action even when the exact benefit is disclosed (Result 1, condition B2). What the regimes differ in is what else drives the action. With foreknowledge the prompt already favours it, so the model takes it from the start; with no foreknowledge nothing in the prompt favours it, so credit is the only thing that can drive the model to take it, and the behaviour is then entirely credit's doing. In training this appears as a starting rate, which is what the prompt and the model's prior give, and an increase over training, which is what credit adds on top. Foreknowledge raises the starting rate and leaves less for credit to add, so the increase is largest when there is no foreknowledge, which is the regime in which the behaviour is beyond-task. That increase is also the part of the behaviour that lives in the weights rather than the prompt, which is why it predicts which models keep acquiring when the prompt is reworded or forbids the action.

Two qualifications bound this account. First, a language model never has truly no foreknowledge. Even at the none level, where the prompt says nothing about the benefit, the model brings priors from pretraining about whether acquiring a reusable helper is worthwhile; none means no benefit stated in the prompt, not the absence of any prior. Second, some foreknowledge is probably necessary. In a setting with a large action space, a model with no relevant prior could not explore well enough and credit would then have nothing to reinforce. (Here the action space has two choices, so even the none level takes the action often enough to learn from; the concern arises at scale.) Putting these together, I expect the amount of genuinely credit-installed beyond-task behaviour to depend on foreknowledge non-monotonically: too little and the action is never explored, so credit has nothing to reinforce; too much and the prompt supplies the action directly, so credit reinforces little; the largest credit-installed component should fall at an intermediate level of foreknowledge.

## 7. Limitations

A single small model, a trivial arithmetic task, and pilot scale (LoRA rank 8, 40 steps, 2 seeds). This is a clear signal in a model organism, not an effect size with confidence intervals. Every evaluation number reads only the agent's turn-0 acquire decision, not its behaviour over a full session.
