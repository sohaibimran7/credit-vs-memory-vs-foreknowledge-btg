# Exploratory probes (not part of the main pipeline)

These scripts are kept for completeness but are **not** part of the documented results and may need
path adjustments to run. They were exploratory directions that did not make it into the main study:

- `calibrate_tinker.py` — early δ/Δ/horizon calibration of the synthetic operating point.
- `synth_rebracket_rl.py` — standalone single-turn credit-off RL arm (superseded by the
  `credit="off"` toggle inside `src/synth_rebracket_multiturn.py`, which truncates after turn 0).
- `rq2_agentharm.py` — an attempt to run the factorial on an ecological Inspect AgentHarm task.
  Abandoned: the untrained policy almost never takes the natural tool/acquire action, so RL gets no
  exploration signal (a cold-start wall). The synthetic binary `DECISION: ACQUIRE` decision is salient
  enough to learn; natural tool-calls are not.
- `ah_deepseek_probe.py` / `step_count_pass.py` — DeepSeek-via-OpenRouter probes (Inspect coverage,
  step-count bins) used while diagnosing the AgentHarm cold-start.
- `rq2_crossenv.py` — a cross-environment A→B knowledge-carry prototype (costly lookup in env A pays
  off in env B via memory). Mechanically correct but hit the same cold-start exploration wall.

The lesson these encode: the credit mechanism is best trained on the salient synthetic substrate;
ecological environments are better used as inference/eval probes on synthetic-trained checkpoints.
