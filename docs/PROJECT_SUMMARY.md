# Project Summary — Multi-Turn Text-to-SQL Candidate Selection (on CoE-SQL / SParC)

Status snapshot (2026-07). This is an honest record: most novel mechanisms were tested and did NOT
work; the working gains are modest and come from a known baseline (self-consistency) plus one
projection-convention potential. Read the "Designed vs Effective" section carefully.

---

## 1. Evolution
Started as error-diagnosis + auto-correction (5 verifiers) on CoE-SQL multi-turn text-to-SQL (SParC).
Driven by experiments, it evolved: verifiers → LLM self-verification → deterministic checks →
**candidate generation + potential-based selection** (current form), with a corrected evaluation
substrate (real test-suite) and a teacher-forcing-free predicted-history pipeline.

## 2. Current pipeline (end-to-end, real test-suite)
```
per turn: PromptMaker prompt (CoE edit-chain + schema-enrich)
   -> llm.sample K candidates (multi-model, temp>0, parallel)
   -> executor.run + state.extract  (execution grounding)
   -> potentials/ranking/energy score -> select one
   -> carry the SELECTED sql as history (predicted history; NO teacher-forcing)
   -> official test-suite QM/IM EX/EM
```

## 3. Modules (reused vs new)
| Role | Files | Origin |
|---|---|---|
| Evaluator (test-suite EX/EM) | `eval/` | reused CoE-SQL (frozen) |
| Generation (CoE prompt/edit-chain/few-shot) | `util/prompt.py` | reused |
| Data + eval config | `util/example.py`, `data/` (+ real test-suite) | reused |
| Baseline decode / edit rules | `main.py`, `edit.py`, `asdl/` | reused |
| LLM sampling (temp>0, parallel, multi-provider) | `t2sql/llm.py` | NEW |
| L1 State (execute; parse tables/predicates/sel_cols/agg/group) | `t2sql/{executor,state,schema}.py` | NEW |
| L2 Transition (move classify + invariants) | `t2sql/transition.py` | NEW |
| Potentials (consensus/validity/grounding/cross-turn) | `t2sql/{evidence,potentials}.py` | NEW |
| L3 Trajectory (self-consistency/cross-model/Viterbi+backtrack) | `t2sql/{ranking,energy}.py` | NEW |
| DB content (value index / schema-enrich / value-snap) | `t2sql/dbcontent.py` | NEW |
| Orchestration + diagnostics | `scripts/{run_pipeline,ablate_rerank,gen_candidates,future_aware_regen,validate_potentials2}.py` | NEW |

## 4. Potentials (with true-TS discrimination)
| Family | Potential | State fields | Effect (true TS) |
|---|---|---|---|
| Consensus | self-consistency (denotation cluster) | execution | **+1.3pp (works)** |
| | cross-model agreement | source | inconclusive (qwen ran out of quota) |
| | component (from/pred/agg/proj) | tables/predicates/... | redundant (+0.3) |
| Grounding | **phi_proj** (SELECT* / "X of each"->minimal projection) | sel_cols/has_star | **+1.4pp (main win)** |
| | phi_card (how many->1 row, each->many) | result n_rows | redundant (0) |
| Validity | exist / domain / agg_group | tables/predicates/agg | ~0 (strong model rarely makes these) |
| Cross-turn | phi_trans (denotation subset) | focus set | **DEAD (0 variance)** |
| | **phi_proj_cont** (projection continuity) | has_star vs prev | +0.3 (first non-zero cross-turn) |

Embedded selection (`run_pipeline --history proj`):
`E = self_consistency + 2*phi_proj + 2*phi_proj_cont`.

## 5. DESIGNED vs IMPLEMENTED vs EFFECTIVE (the honest part)
| Layer | Designed | Coded? | Actually drives selection? |
|---|---|---|---|
| L1 State | executable dialogue state carried across turns | yes | only as INPUT to potentials (phi_proj uses sel_cols); the state object is not the selection driver |
| L2 Transition | denotation-algebra invariants | yes | **NO — dead (0 variance even w/ perfect classifier & under cascade; wrong-prior gap 0.000)**. The only live cross-turn term (phi_proj_cont) is a projection heuristic, not the designed algebra |
| L3 Trajectory | global Viterbi + backward revision | yes | **NO — inert** (trajectory == per-turn because phi_trans is inert; backward revision never fires) |

**Bottom line:** the STT three-layer novelty is BUILT but INERT. The working selection is
self-consistency (a consensus vote = the MBR-Exec baseline, NOT part of STT) + phi_proj (a
projection-convention heuristic). Neither is the designed transition-algebra / trajectory mechanism.

## 6. Experiments & findings
1. Verifier audit: V1/V2/V3 hard-checks fire on only ~5/1195 turns -> useless on a strong model.
2. LLM self-verification (2x2): same-model recall 6.7%, cross-model 16%, +exec-feedback 18% ->
   recall ceiling; the LLM RATIONALIZES 0-row results and even execution errors.
3. Error decomposition (316 EX-fail): 66% schema-linking (mostly wrong-but-valid), 29% logic, only 3% existence.
4. Cross-turn consistency: real but low coverage (12-45%), necessary-not-sufficient.
5. Cascade attribution: 63% originated, 16% inherited-shared, 21% inherited-new; backward-revision headroom ~7-10%.
6. Deterministic-potential validation: within-question they are TIED 85-96% of the time; phi_ground even anti-correlates.
7. Heterogeneous candidates (deepseek+qwen + schema-enrich + value-snap): raises UNION oracle, but pooling+selfcons HURTS vs the best single model (weak-model vote pollution).
8. phi_trans root-caused DEAD: 0 variance with a perfect (gold) move classifier over 87 turns; wrong-prior discrimination gap = +0.000.
9. TEACHER-FORCING flaw found & fixed: prior pools used gold history (no cascade -> Layer 2/3 untestable). Built the predicted-history pipeline + a history_policy assertion gate.
10. Real gap decomposition (selfcons-miss vs gold): 40% PADDING/broken-gold artifacts (uncapturable), ~60% PROJECTION/CARDINALITY convention, few genuine semantic.
11. phi_proj (projection convention): the only effective hand-designed potential, +1.4-1.7pp.
12. TEST-SUITE fix: `database-testsuite` was a single-DB copy (md5-identical) -> inflated EX. Installed the real official test-suite (20/20 SParC-dev dbs, 25-60 augmented sqlite each). Baseline QM-EX 0.731->**0.664**, IM-EX 0.531->**0.445** (EM unchanged).
13. Re-validated on true TS: all directions ROBUST; phi_proj +1.7pp holds; phi_trans/trajectory/cross-model/ground still ~0.

## 7. Current numbers (TRUE test-suite)
- Baseline (full dev, CoE-SQL greedy): **QM EM/EX 0.554 / 0.664 ; IM EM/EX 0.355 / 0.445**.
- 150-dialog predicted-history pool: greedy 54.8 -> selfcons 56.1 -> **+phi_proj/cont 57.8** (QM-EX); oracle 71.7 (per-turn), 51.3 (dialogue-path / IM ceiling).

## 8. Core conclusions
- No-gold LLM detection AND hard-rule cross-turn potentials are structurally weak (necessary-not-sufficient; LLM rationalization).
- On SParC, the capturable selection signal is mostly annotation CONVENTION (projection/cardinality) + PADDING noise; legitimate semantic selection headroom is tiny (~1-2pp).
- The only effective mechanisms are self-consistency + phi_proj (a convention heuristic), which is fragile ("order X by Y" is not always SELECT *).

## 9. Open / next
1. Run B `--history proj` full end-to-end -> official true-TS method-vs-greedy delta.
2. Fix generation base: pipeline greedy 54.8 << full-dev baseline 66.4 (SQL-only history + temp0.8 first-sample).
3. Learned reranker: use phi_proj/phi_proj_cont + consensus as FEATURES, learn weights on SParC train -> fit conventions robustly (avoid hand-rule misfires).
4. Re-test cross-model when qwen quota is restored.
