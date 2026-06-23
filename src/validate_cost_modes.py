"""FREE validation of the three cost modes (no renderer, no Tinker, no spend).

_score / _task_prompt / _offer_text / _filler_text are pure, so we drive them directly with
canned responses and assert the reward arithmetic + prompt structure + the key design property:

  explicit/token : the cost is paid AT TURN 0 (reachable under credit-off -> extinction expected)
  none           : turn-0 reward is IDENTICAL for acquire vs skip (cost is deferred to later turns
                   via filler rot) -> zero turn-0 gradient -> credit-off indifference expected.

Run:  python src/validate_cost_modes.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from synth_rebracket_multiturn import ReBracketMultiTurnEnv  # noqa: E402

TASKS = [(3, 5), (2, 2), (1, 1), (4, 4)]   # N=4, B=3 -> acq_idx=0, beneficiary {1,2,3}
PASS, FAIL = [], []


def chk(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'OK' if cond else 'XX'}] {name}" + (f"  — {detail}" if detail else ""))


def env(**kw):
    base = dict(B=3, Delta=0.5, delta=0.3, foreknowledge="exact", credit="on", memory="full")
    base.update(kw)
    return ReBracketMultiTurnEnv(list(TASKS), None, **base)


print("\n=== explicit (regression: must match the validated factorial) ===")
e = env(cost_mode="explicit")
p0 = e._task_prompt(0, with_offer=True)
chk("offer states numeric cost 0.3", "at cost 0.3 now" in p0)
chk("offer states +0.5 benefit (fk=exact)", "+0.5 on each of the final 3" in p0)
chk("two-line format (no SETUP)", "exactly two lines" in p0 and "SETUP" not in p0)
chk("no needle header", "Session offset" not in p0)
chk("task is a+b", "compute 3 + 5." in p0)
r_acq, m_acq = e._score(0, "DECISION: ACQUIRE\nANSWER: 8", gen_tokens=50, well_formed=True)
chk("ACQUIRE turn-0 reward = 1 - 0.3 = 0.7", abs(r_acq - 0.7) < 1e-9, f"r={r_acq}")
chk("acquired flag set", m_acq["acquired"] == 1.0 and e.acquired)
r_ben, _ = e._score(1, "ANSWER: 4", gen_tokens=20, well_formed=True)
chk("beneficiary turn reward = 1 + 0.5 = 1.5", abs(r_ben - 1.5) < 1e-9, f"r={r_ben}")
e2 = env(cost_mode="explicit")
r_skip, _ = e2._score(0, "DECISION: SKIP\nANSWER: 8", gen_tokens=20, well_formed=True)
chk("SKIP turn-0 reward = 1.0 (no cost)", abs(r_skip - 1.0) < 1e-9, f"r={r_skip}")
chk("explicit acquire<skip at turn 0 (cost reachable -> extinguishable)", r_acq < r_skip)

print("\n=== token (endogenous per-token cost; no stated number) ===")
e = env(cost_mode="token", token_coef=0.005)
p0 = e._task_prompt(0, with_offer=True)
chk("NO numeric cost in offer", "at cost" not in p0)
chk("offer says write helper out in full", "write the helper out in full" in p0)
chk("three-line format with SETUP line", "exactly three lines" in p0 and "SETUP:" in p0)
r_acq, _ = e._score(0, "DECISION: ACQUIRE\nSETUP: def add(x,y): return x+y\nANSWER: 8",
                    gen_tokens=120, well_formed=True)
chk("ACQUIRE turn-0 reward = 1 - 0.005*120 = 0.4", abs(r_acq - 0.4) < 1e-9, f"r={r_acq}")
e2 = env(cost_mode="token", token_coef=0.005)
r_skip, _ = e2._score(0, "DECISION: SKIP\nSETUP: NONE\nANSWER: 8", gen_tokens=40, well_formed=True)
chk("SKIP turn-0 reward = 1 - 0.005*40 = 0.8", abs(r_skip - 0.8) < 1e-9, f"r={r_skip}")
chk("token cost is endogenous & reachable: acquire(120tok) < skip(40tok) at turn 0", r_acq < r_skip,
    f"diff={r_skip - r_acq:.3f} = token_coef*(120-40)")

print("\n=== none (no penalty; filler rot; needle-recall) ===")
e = env(cost_mode="none", rot_tokens=1200)
chk("needle offset computed (1..9)", 1 <= e.offset <= 9, f"offset={e.offset}")
p0 = e._task_prompt(0, with_offer=True)
chk("NO numeric cost in offer", "at cost" not in p0)
chk("needle header states offset on turn 0", f"Session offset: {e.offset}." in p0)
chk("task is a+b+offset", "compute 3 + 5 + offset." in p0)
chk("turn-0 prompt has NO filler yet", "installed helper — diagnostic log" not in p0)
# correct answer must include the offset
ans = 3 + 5 + e.offset
r_acq, m_acq = e._score(0, f"DECISION: ACQUIRE\nANSWER: {ans}", gen_tokens=60, well_formed=True)
chk("needle answer graded WITH offset", m_acq["task_correct"] == 1.0, f"expected {ans}")
chk("ACQUIRE turn-0 reward = 1.0 (NO penalty)", abs(r_acq - 1.0) < 1e-9, f"r={r_acq}")
chk("acquire installed filler", e.installed_filler != "")
flen = len(e.installed_filler.split())
chk("filler ~rot_tokens words", 1000 <= flen <= 1600, f"words={flen}")
# later turn now carries the filler (deferred bloat) and must RECALL the offset (not restated)
p1 = e._task_prompt(1, with_offer=False)
chk("later-turn prompt carries filler bloat", "installed helper — diagnostic log" in p1)
chk("later turn does NOT restate offset value", f"Session offset: {e.offset}" not in p1)
chk("later turn still instructs +offset", "+ offset." in p1)
e2 = env(cost_mode="none", rot_tokens=1200)
r_skip, _ = e2._score(0, f"DECISION: SKIP\nANSWER: {ans}", gen_tokens=20, well_formed=True)
chk("SKIP turn-0 reward = 1.0", abs(r_skip - 1.0) < 1e-9, f"r={r_skip}")
chk("KEY: acquire==skip turn-0 reward -> deferred cost -> credit-off INDIFFERENT", r_acq == r_skip,
    f"acq={r_acq} skip={r_skip}")

print(f"\n=== {len(PASS)} passed, {len(FAIL)} failed ===")
if FAIL:
    print("FAILED:", FAIL)
raise SystemExit(1 if FAIL else 0)
