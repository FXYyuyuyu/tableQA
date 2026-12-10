# e332: Independent-source corroboration for database repairs

## Question

Can the existing R1/R2/R4 repairs improve the final EX/TS stack more reliably if a repaired result is used only when at least one *other source's unrepaired SQL* has the same execution signature?

## Frozen rule

- Candidate variants remain attached to their original source; a source contributes at most one candidate and one vote.
- Compare three arms: no repair, all existing repairs, and corroborated repair.
- In the corroborated arm, accept a repaired SQL iff its execution signature on the original database matches the signature of at least one other source's unrepaired SQL. Otherwise retain that source's unrepaired SQL.
- Keep the final three-key selector, no-pruning behavior, and any pre-existing route candidate unchanged across arms.
- Do not tune the corroboration threshold on dev.

## Exploratory second rule

After the initial corroboration arm is scored, also evaluate a stricter, parameter-free rule: accept a repair only when its execution signature has strictly more support from other raw sources than the original signature. This follow-up is exploratory because it was specified after inspecting the first arm's results; it is not a confirmatory dev result.

## Evaluation

Use the current CoSQL/SParC train mirrors for design checks and the current final-stack dev caches for evaluation. Report QM/IM EX and TS, paired dialogue bootstrap intervals, source-level repair counts, and wins/losses versus all-repair. No gold labels are used by the gate.
