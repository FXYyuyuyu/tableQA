# STT: State–Transition–Trajectory
### Grounded, energy-based trajectory decoding for conversational text-to-SQL

> One line: recast conversational text-to-SQL from **greedy per-turn generation** to
> **minimum-energy trajectory decoding over executable dialogue states**, where heterogeneous
> **evidence** (execution / transition / schema / grounding) defines the energy, and global
> decoding lets later turns revise earlier ones.

This document is grounded in measurements on the reproduced CoE-SQL / deepseek-v4-pro / SParC run
(1195 dev turns, 316 EX-fail). All percentages below are measured, see `scripts/`.

---

## 0. Why (the empirical case)

| Finding | Number | Source | Consequence for design |
|---|---|---|---|
| LLM self-verification recall ceiling | 6.7% self / 16% cross / 18% +exec | self_verify | detection can't be delegated to LLM judgment |
| LLM rationalizes execution anomalies | value errors 0/3 flagged w/ "0 rows" | self_verify | need DETERMINISTIC checks, not LLM "is it right?" |
| existence errors (V1 territory) | only 3% | analyze_error_types | drop existence checking |
| errors that RUN FINE + non-empty | **91%** | M2 | pure execution **validity** filter is nearly useless |
| of those, wrong result shape/arity | **50%** of all EX-fail | M2 | **type/shape grounding is irreplaceable** |
| originated (single-turn) vs cascade | 63% / 16% shared / 21% new | cascade attribution | 63% need local candidate quality |
| backward-revisable (future reveals fix) | 22–32 turns (~7–10%) | backward headroom | the novel multi-turn lever |
| gold transitions covered by 6 move types | **97.4%** | M1 | the algebra is data-derived, not invented |

Central tension: **consistency ≠ correctness** — a dialogue can coherently use a wrong-but-valid
column throughout. So the energy needs an *intent-bearing but gold-free* term (grounding), not just
self-consistency.

---

## 1. Objects & notation

```
Dialogue: questions q_1..q_T, each with K candidate SQLs C_t = {c_t^1..c_t^K}.
Goal: pick a trajectory s_1..s_T (s_t ∈ C_t) of minimum energy E.
```

- **State σ_t** (executable dialogue state of a candidate):
  `active_tables A_t`, `predicate ledger P_t = {(col,op,val,origin_turn)}`,
  `focus denotation F_t` (the executed key row-set), `focus key K_t` (entity PK for cross-projection
  alignment), `projection/agg context G_t`. F_t and K_t come from **execution**.
- **Transition τ_t**: the discourse move q_{t-1}→q_t, one of the 6 typed moves (§2).
- **Evidence**: any signal about correctness — execution result, transition type, schema facts,
  grounding. Each becomes an energy **potential** (§3).

---

## 2. Layer 2 — Transition Algebra  (Invariant = Definition, Operator = Implementation)

A move type τ is **defined by its invariant** I_τ (a checkable predicate over denotations) and
**implemented by its operator** O_τ (a re-applicable state update). Verification uses I_τ;
re-decoding uses O_τ. This separation is what makes backward revision well-defined (Q4): when an
earlier state changes, re-apply O_τ; to score consistency, check I_τ.

| Move τ | Invariant I_τ (DEFINITION, checked by execution) | Operator O_τ (IMPLEMENTATION) | gold freq (M1) |
|---|---|---|---|
| REFINE  | F_t ⊆ F_{t-1} (same proj) | add predicate | 11.5% |
| RELAX   | F_t ⊇ F_{t-1} | drop/loosen predicate | 1.2% |
| AGGREGATE | F_t = agg(F_{t-1}) | wrap aggregate | 17.3% |
| EXCEPT  | F_t ∩ F_{t-1} = ∅ | negate predicate | 8.8% |
| PROJECT | π_K(F_t) ~ π_K(F_{t-1}) via focus key K | change projection, keep predicates | **53.5%** |
| EQUAL   | F_t = F_{t-1} | no-op | 5.3% |
| (OTHER) | none (no constraint) | reset | 2.6% residual |

- **Completeness** is empirical, not a-priori: 6 types cover **97.4%** of gold transitions; OTHER is
  a graceful catch-all contributing zero energy. Re-derive the same way on CoSQL to show stability.
- **Caveat (load-bearing):** PROJECT dominates (53.5%) and has the *weakest* invariant — it needs
  focus-key K_t alignment (same entities, different columns). This is exactly why State carries K_t.
- τ_t is labeled by an LLM (an easy CLASSIFICATION, not a correctness judgment → dodges the
  self-verify wall); the invariant is then verified by **execution** (deterministic).

---

## 3. Layer 3 — Trajectory Inference  (Energy over Evidence)

Decode `argmin_{s_1..s_T} E`, with energy = sum of **evidence potentials**:

```
E(s_1..s_T) =  Σ_t [ φ_valid(s_t) + φ_ground(s_t,q_t) + φ_schema(s_t) ]     ← UNARY  (per turn)
            +  Σ_t [ φ_trans(σ_{t-1}, σ_t ; τ_t) ]                          ← PAIRWISE (per edge)
```

Evidence → potential map (everything in the method is one of these):

| Evidence source | Potential | Arity | What it catches | Measured value |
|---|---|---|---|---|
| Execution (run; F_t; result types) | φ_valid + supplies F_t/types | unary + feeds pairwise/ground | crashes / empties | only ~9% (M2) |
| Grounding (result type/shape match; question↔SQL faithfulness) | φ_ground | unary | wrong-but-valid columns, dropped/extra filters | **+50%** over φ_valid (M2) |
| Schema (FK legality, faithfulness) | φ_schema | unary | illegal joins | small |
| Transition (LLM type → invariant) | φ_trans | pairwise | cross-turn inconsistency / cascade | 16–37% (M3 + backward) |

**Decoding = Viterbi/beam over the trellis** (nodes = candidates, edges = transitions). The KEY
point: the global minimum-energy path **already performs backward revision** — an earlier turn's
node is chosen to minimize the *whole* trajectory's energy, including downstream edges. So
"later turns revising earlier turns" = global decoding vs greedy, no special machinery.
Complexity O(T·K²).

**Candidate generation** must be *interpretation-diverse* (vary schema-linking of ambiguous
mentions, join paths, structure) so the correct interpretation is present in C_t (attacks the 63%
originated). Diversity, not just temperature.

**v1 (build first):** pre-generate K diverse candidates per turn → execute → score evidence →
Viterbi. Backward revision happens *among the K* with no edit-staleness (we carry full SQL +
state per candidate, not edit-diffs). **v2:** when the correct candidate is absent from C_t, use
future evidence to regenerate an early candidate via O_τ (future-aware regeneration).

---

## 4. Experiments (ablations ARE the evidence)

Stepwise, each increment maps to a measured headroom:

1. **Local-only** (best-of-K by φ_valid + local score) — strong per-turn baseline; takes the 63%.
2. **+ φ_ground** — grounded selection; attacks consistent-but-wrong (M2: +50% over validity).
3. **+ φ_trans (forward Viterbi)** — adds cross-turn consistency.
4. **+ global Viterbi (backward revision)** — 3→4 delta = backward headroom (predicted on the
   22 self-corroborating dialogues; existence-proved by future-aware regeneration).

Plus: **type-grounding vs execution-filter** ablation (M2 prediction: +50%); **backward-revision
case study** on the 22 named dialogs; settings with headroom (**CoSQL**, a weaker base model)
alongside deepseek-v4-pro.

---

## 5. Limitations (state up front)

- φ_ground is weak/noisy (type/shape ≠ hard truth; arity includes benign `*`-vs-col granularity) →
  calibrate weights; finer value-type matching needed.
- τ classification errs → gate by re-checking I_τ; on misclassification degrade to OTHER (no constraint).
- consistent-but-wrong only *partially* addressed (cases φ_ground can't see still slip).
- v2 backward regeneration is costly and assumes operator/prior-independence, not always true.
- gains ∝ candidate diversity × setting cascade-severity.

---

## 6. Implementation map (build order)

```
t2sql/
  executor.py    # run(sql,db)->ExecResult(status,cols,rows); deterministic; testable now
  state.py       # extract_state(sql, exec_result, schema)->State (focus key/denotation)
  transition.py  # INVARIANTS[type](prev,cur)->bool (definition); OPERATORS[type] (impl)
  evidence.py    # phi_valid / phi_ground / phi_schema / phi_trans -> energy
  energy.py      # trajectory_energy(path, transitions); weights
  decode.py      # viterbi/beam over trellis -> best path (backward revision = global argmin)
  llm.py         # generate(prompt,n,temp)->candidates ; classify_transition ; (repair)
  generate.py    # interpretation-diverse candidate generation per turn
  run.py         # driver: per dialogue -> generate -> execute -> score -> decode -> eval
eval/            # FROZEN test-suite evaluator (credibility anchor)
```

**Deterministic core first** (executor, state, transition, evidence-minus-LLM, energy, decode):
fully testable on the existing `detailed.json` / `coe.json` candidates WITHOUT any API. LLM parts
(generate, classify_transition) come second.
