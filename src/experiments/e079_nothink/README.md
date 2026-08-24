# e079 — NO-THINK HISTORY (single causal chain, DashScope API)

## Question
The carried dialogue history is the model's FULL response, including the `<think>` reasoning draft
(~1.3k tokens/turn). e077 showed this makes the system chaotically sensitive: dialogs whose turn-0 SQL
was **byte-identical** still flipped 61 downstream turns purely because the think wording differed.
Does stripping `<think>` from the history — while keeping the complete structured block
(INTENT/OPERATION/COREF/LINK/PROJECTION/SQL) — help?

Distinct from the failed e008a `history_mode='state'`, which REPLACED the response with a lossy
`focus:/constraints:/SELECT` summary. Here nothing is lost except the reasoning draft.

## Setup
- Model: `qwen3-8b` via DashScope (think mode requires STREAM; reasoning arrives in `reasoning_content`).
- Single causal chain per condition: each turn's history = that condition's OWN previous responses.
- A = history keeps `<think>`; B = history strips it. Only variable: `history_nothink`.
- Full dev: 422 dialogs / 1203 turns. Failure rate instrumented (0%).
- Implementation: `history_nothink` in `RunConfig`; `StructuredPrompter` strips `<think>...</think>`
  when rendering carried assistant turns.

## Run
```bash
DASHSCOPE_API_KEY=... PYTHONPATH=src:. \
  python src/experiments/e079_nothink/ab.py --n 422 --workers 20
```

## Result (full dev, 0% API failures)
| scope | A think-history | B no-think | delta | McNemar |
|---|---|---|---|---|
| all turns (1203) | QM-TS 64.34 / IM-TS 41.00 | 66.00 / 44.31 | **+1.66 / +3.31** | chi2=3.12 n.s. |
| turn>=1 (781) | 59.28 | 61.59 | +2.30 | chi2=2.89 n.s. |

By depth: turn0 +0.5 (no history exists -> the intervention is a no-op there), turn1 +2.1,
turn2 +2.6, turn3+ +2.3 — the gain grows with depth, i.e. it acts on the history.

## Caveats
- Not statistically significant on its own (chi2 3.12 / 2.89).
- API numbers run ~1.5pp below local vLLM (calibrated in e063); NOT a deployable number.
- See e080 for the stack-level test and the transfer caveat.
