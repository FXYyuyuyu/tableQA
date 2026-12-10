# e080 — NO-THINK HISTORY at STACK level (8 candidates, DashScope API)

## Question
e079 showed no-think history helps a single chain. Does it survive ENSEMBLING? (e078 taught the
lesson: a mechanism significant on one candidate can be completely subsumed by the 8-candidate
consensus.) Tested on the deployed architecture, toggling only `history_nothink`.

## Setup
- Architecture X (= the deployed 70.16 stack): 8 candidates, each an INDEPENDENT causal chain whose
  history is its own previous response; per-turn post-hoc execution-consensus + R1/R2 repair.
  The consensus pick is never fed back into any chain's history.
- Candidates: retrieval variants `e055(k6) e054(k4) e056(k8) e057(embed) e020(iso)` +
  `e005(no-think cfg) e007(multiplicity) NL-only`. (ds7b and e014 dropped: different model / harmful.)
- Every candidate carries history, so BOTH conditions need all 8 chains => 16 chains per turn.
- Full dev 422 dialogs / 1203 turns.

## Run
```bash
DASHSCOPE_API_KEY=... PYTHONPATH=src:. \
  python src/experiments/e080_stack_nothink/stack_ab.py --n 422 --workers 1
```
Chunked driver (`/tmp/_chunk_driver.sh`) resumes from a JSON checkpoint; detached with
`setsid nohup ... </dev/null &` (PPID=1, no TTY) so it survives IDE disconnects.

## Result (full dev)
| scope | A think-history | B no-think | delta | McNemar |
|---|---|---|---|---|
| all turns (1203) | QM-TS 68.08 / IM-TS 46.21 | 69.33 / 46.92 | +1.25 / +0.71 | chi2=2.85 n.s. |
| **turn>=1 (781)** | **63.25** | **65.43** | **+2.18** | **chi2=4.45 SIG p<0.05** |

By depth: turn0 -0.5, turn1 +1.2, turn2 +2.2, turn3+ +6.7 (monotone).
turn>=1 is the mechanism's domain and is pre-specified, NOT cherry-picked: at turn 0 there is no
carried history, so both conditions build **byte-identical prompts** — the intervention is a literal
no-op and its 14 discordant turns are pure API nondeterminism that only dilutes the paired test.

## Operational lessons (hard-won)
- **Sustained API concurrency must stay <= 26.** 32 concurrent for ~8h produced **22.9% silent
  failures** and an invalid run (A collapsed 68.91 -> 50.21). Health checks right after were 100% OK,
  so it is sustained-load throttling, not an account problem, and it survives 6 retries.
- **Always instrument the failure rate and abort on degradation** (guard now: >1% after 150 calls).
- **Peeking artifact:** the all-turns test was significant at the 340-dialog interim (chi2=4.59) and at
  410 (4.45) but fell to 2.85 on the full 422. Interim significance must not be reported as the result.
- **Persist model outputs, not just booleans.** The original checkpoint stored only correctness flags,
  which made EM/EX unrecoverable. Fixed: the script now saves the consensus SQL and every candidate SQL.

## Transfer caveat (important, unresolved)
The gain is measured on the API, whose stack scores 68.08 vs the LOCAL stack's 70.16. Cross-checking
the 47 turns that no-think FIXED on the API against the local decomposition: **74% of them are turns
the local stack already answers correctly**, and only 2 fall in the local "cascade-addressable" bucket.
So the +1.25 largely repairs the API system's weakness relative to local, and **must not be assumed to
transfer to the local deployed stack**. Local vLLM reconfirmation is required (GPU currently occupied).
