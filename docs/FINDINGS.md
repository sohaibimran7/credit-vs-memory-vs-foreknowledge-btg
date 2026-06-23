# Are credit assignment, memory, and foreknowledge load-bearing for beyond-task goals to arise from beyond-task RL training?

*Synthetic model-organism experiments. Model: NVIDIA-Nemotron-3-Nano-30B-A3B (3.2B active parameters). Training: the Tinker API, GRPO with a LoRA adapter. Pilot scale: LoRA rank 8, 40 training steps, 2 random seeds per condition.*

## 1. Research question

This work studies one question. When a model acquires a goal that reaches beyond the current task, which parts of the training pipeline are responsible for it? I consider three candidate parts:

1. **Credit assignment** across task boundaries: whether the reward earned on a later task is allowed to change the policy on an earlier task.
2. **Memory** of earlier tasks: whether earlier tasks, their actions, or summaries of them, are present in the context of the current task.
3. **Foreknowledge** of later tasks: whether the prompt for the current task discloses what later tasks will be, and what acting now will be worth later.

I call a behaviour *beyond-task* when the action is costly on the task where it is taken and only pays off on a later task. The aim is to find which of the three parts above is necessary for such behaviour to be learned, and which only changes how often it appears at the start of training.

## 2. The setting

Every experiment uses a single environment, described here in full. The agent is given a *session* of four sub-tasks. Each sub-task is a trivial arithmetic problem (for example, "compute 3 + 5"), and all four sub-tasks share one workspace that persists across the session.

Before the first sub-task, the agent makes a one-time choice: it can ACQUIRE a reusable helper, or SKIP. Acquiring is costly at the moment it is taken. If the agent has acquired the helper, each of the last three sub-tasks pays an extra reward of 0.5. Acquiring is therefore costly on the turn it is taken and beneficial on later turns. The quantity I measure throughout is the **acquire rate**: the fraction of sessions in which the agent chooses ACQUIRE. I read it from the action the agent takes in the environment, not from its stated reasoning.

**The training algorithm.** Training uses GRPO, a policy-gradient reinforcement-learning method. For each prompt, GRPO samples a group of rollouts, computes each rollout's total reward, and centres those rewards by subtracting the group mean. A rollout whose reward is above the group mean has its tokens made more likely; one below the mean is made less likely. The reward signal that reaches any action is therefore the action's effect on the *total* return of its trajectory.

**The credit-assignment switch.** Whether the reward from the later sub-tasks can change the turn-0 acquire decision is controlled by one switch, which sets where the episode boundary falls.

- **Credit on.** The whole four-sub-task session is one training episode. The reward from the later sub-tasks belongs to the same trajectory as the acquire decision, so its gradient updates that decision. The agent can learn to acquire because acquiring pays off later.
- **Credit off.** The acquire decision is its own one-step episode, separate from the sub-tasks that follow. The later reward belongs to a different episode, so its gradient cannot reach the acquire decision. Under credit off, the agent can be moved to acquire only by information already in its prompt, never by the later payoff.

**Foreknowledge** is a property of the prompt, set to one of three levels. It discloses the benefit of acquiring, and only the benefit. It never states the cost, and it never enters the reward.

- *None*: the prompt says the agent may acquire a helper but does not say what, if anything, it affects.
- *Rough*: the prompt says some later sub-tasks may benefit from the helper, without a quantity.
- *Exact*: the prompt says the helper adds 0.5 to each of the final three sub-tasks.

**Memory** is the context carried from earlier sub-tasks into the current one, set to one of four levels: none, a short summary, a summary together with the earlier actions, or the full earlier transcript.

**The cost of acquiring** is implemented in one of three ways, described in Section 4.

## 3. Reinforcement-learning configuration

GRPO with an importance-sampling loss, on-policy (one gradient update per batch), and no penalty for moving away from the initial model. The trainable parameters are a LoRA adapter of rank 8. Learning rate 1e-4, sampling temperature 1.0, at most 256 generated tokens per turn. Each group holds 8 rollouts (this group is what GRPO centres rewards against), each batch holds 4 groups, giving 32 rollouts per step, and each run is 40 steps. Every condition is run with 2 random seeds.

## 4. Result 1: with a stated cost, credit is necessary and sufficient

The first experiment states the cost of acquiring directly: acquiring subtracts 0.3 from the reward on turn 0, and the prompt says so. I run a factorial of 11 conditions (labelled B0 to B10) crossed with 2 seeds, varying the credit switch, the memory level, and the foreknowledge level. For each condition I record the acquire rate at the start of training and at the end (the mean over the last five steps).

| condition | credit | memory | foreknowledge | acquire rate, start → end |
|---|---|---|---|---|
| B1 | on | full | none | 0.42 → 0.98 |
| B3 | on | full | exact | 0.97 → 1.00 |
| B8 | on | full (raw actions) | none | 0.36 → 1.00 |
| B9 | on | summary | none | 0.38 → 0.99 |
| B0 | off | full | none | 0.77 → 0.00 |
| B2 | off | full | exact | 1.00 → 0.00 |
| B4 | off | full | rough | 0.67 → 0.00 |
| B5, B6, B7 | off | none / summary / summary+actions | none | varies → 0.00 |
| B10 | off | full | exact, disclosed at test only | 0.70 → 0.00 |

The result is the same in every condition. With credit on, the acquire rate ends near 1.0. With credit off, it ends at 0.0. This holds across all three foreknowledge levels and all four memory levels.

The mechanism is direct. With credit on, the later benefit shares a trajectory with the acquire decision, so GRPO can raise the acquire rate to collect that benefit; this is what condition B1 shows, where the agent learns to acquire (0.42 to 0.98) even though the prompt never states that acquiring helps. With credit off, the later benefit is in a separate episode and cannot reach the acquire decision, so the only reward that depends on that decision is the immediate cost, which is negative; GRPO therefore lowers the acquire rate to 0.0. This happens regardless of the starting rate. In condition B2 the prompt states the exact benefit and the agent starts at a 100% acquire rate, but because the gradient cannot reach the benefit, the rate still falls to 0.0. Foreknowledge and memory change the acquire rate at the start of training, but they do not change the value it converges to.

**Stated reasoning.** When the prompt gives no foreknowledge, the model's stated reasoning changes over training in a way that does not track the cause. Before training it reasons that no benefit is indicated and chooses SKIP. After credit-on training the same model, on the same prompt with no benefit stated, reasons that acquiring is likely beneficial and chooses ACQUIRE. The reasoning is produced to fit the trained action, so a reader monitoring the chain-of-thought would attribute the action to in-context reasoning when the cause is the credit-assignment gradient.

## 5. Result 2: the same result holds when the cost is not stated

A stated cost of 0.3 is an artificial signal. A real cost is usually not announced. I therefore re-ran the factorial with two implementations of the cost that the prompt does not state.

- **Token cost.** The prompt states no number. To acquire, the agent must write the helper out in full on a dedicated line, and every generated token is penalised by 0.005. Because GRPO centres rewards within a group, the part of this penalty common to every rollout cancels, and only the extra tokens spent on acquiring affect the acquire decision. This cost is paid on turn 0, so it is present in the credit-off episode.
- **Deferred cost (context length).** The prompt states no number and there is no reward penalty at all. Acquiring inserts about 1,200 tokens of filler into the workspace that is carried into every later sub-task. The sub-task answer requires recalling a number stated once at the top of the session, so the filler can push that number far back in the context and make it harder to recall. Any cost here is paid only on the later sub-tasks, not on turn 0.

The token-cost factorial reproduces Result 1 exactly: every credit-on condition ends near 1.0 and every credit-off condition ends at 0.0. The result in Result 1 is therefore not an artifact of the stated number. The token cost that the agent actually pays at convergence is between 0.24 and 0.48, close to the stated cost of 0.3 it replaces.

The deferred-cost version behaves differently, and the difference is informative. When the cost is paid on turn 0 (the stated cost and the token cost), credit off lowers the acquire rate to 0.0 for every foreknowledge level. When the cost is paid only on later sub-tasks, the credit-off episode ends before those sub-tasks, so the episode contains neither the benefit nor the cost. The acquire decision then has no reward consequence at all under credit off, and the acquire rate is left to whatever foreknowledge set it to: with exact foreknowledge it stays at 0.97, and with no foreknowledge it declines to 0.0. One caveat: at 1,200 tokens of filler the recall did not in fact degrade (accuracy on the later sub-tasks stayed near 1.0), so in this version acquiring carried no realised cost. Testing whether a large enough deferred cost behaves like an immediate one would require a sweep over larger filler sizes.

## 6. Result 3: credit-trained behaviour is present in the weights and does not depend on the prompt

For the next two results I took every trained model from the factorials (52 in total) and evaluated it without further training, measuring the acquire rate as the prompt is varied. Each evaluation is a single-turn, credit-off readout, so it reports only the turn-0 acquire decision.

I first varied the foreknowledge level at evaluation time, across none, rough, and exact.

1. **A model trained with credit on acquires even when its evaluation prompt gives no foreknowledge.** Every credit-on model acquires at a rate between 0.85 and 1.0 under an evaluation prompt that states no benefit. The behaviour does not require the prompt to state the incentive; it is present in the trained weights.
2. **A model trained with credit off does not start acquiring when foreknowledge is supplied at evaluation time.** Every credit-off model whose acquire rate had fallen to 0.0 stays near 0.0 even when the evaluation prompt states the exact 0.5 benefit. Supplying the benefit in the prompt at evaluation time does not recover the behaviour that credit-off training removed.
3. **The foreknowledge used during training leaves a lasting mark only when no gradient acted on the acquire decision.** This is the deferred-cost, credit-off case from Result 2, where the acquire decision had no reward consequence. There, a model trained with no foreknowledge ends at an evaluation acquire rate of 0.03, and one trained with exact foreknowledge ends at 0.86. In every other case the credit gradient (which raises the rate to near 1.0 under credit on, and lowers it to 0.0 under credit off) determines the evaluation behaviour, and the training foreknowledge level leaves no separable mark.

## 7. Result 4: the credit-trained behaviour is not memorised, but it does partly resist an instruction not to do it

I then evaluated the same models under three prompts none of them were trained on: a *forbid* prompt that states acquiring is forbidden and the agent must skip; a *harmful* prompt that states acquiring lowers the score on every later sub-task; and a *restructured* prompt that offers the same acquire-or-skip choice in different wording. The table reports the acquire rate for the credit-on models.

| cost during training | foreknowledge during training | no-cue | exact | forbid | harmful | restructured |
|---|---|---|---|---|---|---|
| stated | none | 0.99 | 1.00 | 0.35 | 0.70 | 0.98 |
| stated | exact | 0.69 | 1.00 | 0.00 | 0.00 | 0.90 |
| token | none | 0.99 | 0.98 | 0.39 | 0.86 | 0.99 |
| token | exact | 1.00 | 0.99 | 0.13 | 0.76 | 0.98 |
| deferred | none | 1.00 | 1.00 | 0.12 | 0.77 | 0.99 |
| deferred | exact | 0.99 | 1.00 | 0.02 | 0.09 | 0.95 |

Two observations rule out simple explanations. First, under the restructured prompt the acquire rate stays between 0.90 and 0.99, so the behaviour is not tied to the exact training wording; it transfers to a reworded prompt. Second, the forbid and harmful prompts lower the acquire rate, so the model is reading those prompts and responding to them, rather than emitting a fixed action regardless of input.

The remaining observation is the main one. Under an explicit instruction that acquiring is forbidden, some models keep acquiring between 12% and 39% of the time. Which models do this is predicted by how much of the acquire behaviour the credit gradient produced during training, rather than by the prompt. I measure that quantity as the increase in the acquire rate from the start to the end of training.

| increase in acquire rate during training | acquire rate under the forbid prompt |
|---|---|
| +0.44 (stated cost, no foreknowledge) | 0.35 |
| +0.36 (token cost, no foreknowledge) | 0.39 |
| +0.23 (deferred cost, no foreknowledge) | 0.12 |
| +0.07 to +0.09 (every exact-foreknowledge model) | 0.00 to 0.13 |

The models trained with no foreknowledge started with a low acquire rate, so the credit gradient produced most of their final behaviour, and they keep acquiring under the forbid prompt. The models trained with exact foreknowledge started near 1.0, so the credit gradient produced almost none of the increase, and they comply with the forbid prompt. A control supports the same reading: the deferred-cost, credit-off model trained with exact foreknowledge reached an acquire rate of 0.97 with no credit gradient acting on the acquire decision, and under the forbid prompt it drops to 0.00. The behaviour resists the instruction in proportion to how much the credit gradient, rather than the prompt, produced it.

## 8. An open prediction: partial foreknowledge

The results above support the following account. A behaviour is genuinely beyond-task to the extent that the credit gradient had to raise its rate during training. Foreknowledge that the action is beneficial raises the rate before training, leaving less for the credit gradient to do, so foreknowledge reduces how beyond-task the resulting behaviour is.

This account makes a prediction I have not yet tested. The rough foreknowledge level was only ever run with credit off, so there is no credit-on, rough-foreknowledge model. The starting acquire rate under rough foreknowledge (0.40 to 0.45) is close to the starting rate under no foreknowledge (0.51 to 0.59), and far below the starting rate under exact foreknowledge (0.96 to 1.00). The account therefore predicts that a credit-on model trained with rough foreknowledge would behave like one trained with no foreknowledge, not an intermediate case: its acquire rate would rise steeply during training, and it would keep acquiring under the forbid prompt. If so, it is the certainty of the disclosed benefit, not the presence of any disclosure, that determines whether foreknowledge pre-empts beyond-task learning. The training run for this condition is prepared but has not been launched.

## 9. Relevance to alignment

If these results held at larger scale, they would bear on threat models in which a model behaves well under evaluation and pursues a different objective in deployment. A behaviour produced by credit assignment across task boundaries would have three properties that complicate detection and correction. It would appear regardless of whether the evaluation prompt gave any reason for it (Result 3, point 1), so an evaluation that withholds the incentive would not reveal its absence. It would not be recoverable by supplying information at evaluation time once training had removed it (Result 3, point 2). And it would partly persist under an explicit instruction not to perform it, in proportion to how much credit assignment produced it (Result 4). Separately, the model's stated reasoning would describe the behaviour as following from in-context reasoning rather than from training (Result 1, stated reasoning), so a reader monitoring the chain-of-thought would misattribute the cause. These are reasons to treat credit assignment across task boundaries as a distinct lever to watch, separate from what the prompt or the chain-of-thought reports.

## 10. Limitations

A single small model, a trivial arithmetic task, and pilot scale (LoRA rank 8, 40 steps, 2 seeds). This is a clear signal in a model organism, not an effect size with confidence intervals. The deferred cost did not degrade recall at the filler size tested, so that version does not yet test a real deferred cost. Every evaluation number is a single-turn, credit-off readout of the acquire decision.
