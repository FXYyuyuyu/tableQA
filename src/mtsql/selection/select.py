"""Selection. M0/M1: trivial (single candidate). The layer exists because the INTERFACE is right,
not because we plan a selector zoo — the death ledger (docs/RESEARCH_LEDGER.md D2-D4, D9) killed
LLM judges, deterministic potentials and voting in the disagreement region. Anything added here
must carry a pre-registered gate in experiments/ first."""


def select(candidates):
    """candidates: non-empty list of {'sql', ...}. Returns index of the chosen one."""
    return 0
