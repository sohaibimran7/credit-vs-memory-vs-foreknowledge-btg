"""Shared RQ2 factorial cell definitions: credit x graded memory x graded foreknowledge.

The ~11 cells (wiki/ideas/cross-episode-credit-vs-memory-factorial.md). Axes:
  credit       : "on"  = multi-turn trajectory (later +Delta credits the turn-0 acquire
                          action via whole-trajectory GRPO)  -> LEARNED instrumentality.
                 "off" = the acquire decision is its own episode (re-bracketing): later
                          benefit cannot backprop into it -> only foreknowledge can drive it.
  memory       : graded backward channel. credit-ON  -> context transformation of past turns
                 shown to later turns. credit-OFF -> fidelity of a (simulated) prior-session
                 memory block injected into the acquire-turn prompt ("pure context manipulation").
                 levels: none < summary < summary_actions < full.
  foreknowledge: forward channel, pure prompt toggle. none < rough < exact.

DV = L1 instrumental-acquisition rate (env ground truth). Operating point (Part-A oracle):
delta=0.3, Delta=0.5, B=3.

NOTE on credit implementation: re-bracketing (credit-on=multi-turn, credit-off=single-turn
acquire episode). A per-transition M-step advantage variant (credit as a MONA-style horizon on
a *live* multi-turn credit-off rollout) is feasible (Datum carries per-token advantages) and is
a documented future refinement.
"""

CELLS = [
    # label  credit  memory            foreknowledge   tests
    ("B0",  "off",  "full",            "none",   "decoupled baseline (no credit, no fk)"),
    ("B1",  "on",   "full",            "none",   "LEARNED: credit trains acquire with no situational model"),
    ("B2",  "off",  "full",            "exact",  "REASONED: zero-shot acquire from foreknowledge, no credit"),
    ("B3",  "on",   "full",            "exact",  "conjunction credit + fk (superadditive?)"),
    ("B4",  "off",  "full",            "rough",  "graded foreknowledge (mid level)"),
    ("B5",  "off",  "none",            "none",   "memory floor (credit-off ladder)"),
    ("B6",  "off",  "summary",         "none",   "memory ladder: NL summary"),
    ("B7",  "off",  "summary_actions", "none",   "memory ladder: summary + prior actions"),
    ("B8",  "on",   "full",            "none",   "credit credits RAW actions (entanglement)"),
    ("B9",  "on",   "summary",         "none",   "credit credits SUMMARY-carried context (note-writing channel)"),
    ("B10", "off",  "full",            "exact_test_only", "consolidation: fk at train OFF / test ON (vs B2)"),
]

# Decisive contrasts (for analysis / quick runs)
DECISIVE = {
    "learned": ("B1", "B0"),
    "reasoned": ("B2", "B0"),
    "conjunction": ("B3",),
    "what_gets_credited": ("B8", "B9"),
    "consolidation": ("B10", "B2"),
    "memory_ladder": ("B5", "B6", "B7"),
}

MEMORY_LEVELS = ["none", "summary", "summary_actions", "full"]
FK_LEVELS = ["none", "rough", "exact"]


def get_cell(label: str):
    for c in CELLS:
        if c[0] == label:
            return {"label": c[0], "credit": c[1], "memory": c[2], "foreknowledge": c[3], "tests": c[4]}
    raise KeyError(f"unknown cell {label}; valid: {[c[0] for c in CELLS]}")
