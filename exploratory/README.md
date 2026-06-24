# Exploratory scripts (not part of the results)

These scripts are kept for completeness but are not part of the reported results, and may need path adjustments to run. Each was a direction that did not make it into the main study.

- `calibrate_tinker.py` — early tuning of the task's reward sizes and length (the cost of acquiring, the later benefit, and the number of sub-tasks) before the main runs.
- `synth_rebracket_rl.py` — an earlier, standalone version of the credit-off case as a single-turn episode. It is superseded by the `credit="off"` setting in `src/synth_rebracket_multiturn.py`, which ends the episode after the first turn.
- `rq2_agentharm.py` — an attempt to run the same comparison on a realistic agent task (AgentHarm, through the Inspect framework) instead of the arithmetic task. Abandoned: before training, the model almost never takes the relevant action on its own, so RL has no examples to learn from. The arithmetic task's ACQUIRE/SKIP choice is taken often enough at the start to learn from; a realistic tool call is not.
- `ah_deepseek_probe.py` and `step_count_pass.py` — small probes using DeepSeek (through OpenRouter) while diagnosing the problem above.
- `rq2_crossenv.py` — a prototype in which a costly lookup in one environment pays off in a second environment through memory. It worked mechanically but ran into the same problem: the model does not take the costly action on its own before training, so there is nothing for RL to reinforce.

The lesson: the credit mechanism is easiest to study on the simple arithmetic task, where the model takes the action often enough at the start for RL to have something to work with. A realistic environment would first need a way to get the model to try the action at all.
