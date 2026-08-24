# e041 Stage-A DATA CARD  (built 2427 examples)

think-eligible selected turns: 2427 (cap 2431; e005/e008a SQL-only NOT counted)
excluded (unidentifiable dirty history): 4
unique dirty-recovery turns kept: 241

provenance (source of the TARGET trace):
  proper-STaR   : 1987  (82%)
  RAG-distill   : 440  (18%)

full-sequence token length (prompt+target):
  p50=2236  p90=3353  p95=3858  max=7480
  > 2048: 1451 (60%) would be filtered at max_seq=2048
  > 3072: 344 (14%) would be filtered at max_seq=3072
  > 4096: 70 (3%) would be filtered at max_seq=4096
  > 6144: 1 (0%) would be filtered at max_seq=6144
  > 8192: 0 (0%) would be filtered at max_seq=8192

turn position: first=859  followup=1568
A-G-THINK gold-consistent (prior preds all correct, think matches gold-H context): 2132/2427 (88%); the rest are think/context MISMATCH (pred-H think paired with gold-H prompt) -> flagged, decide at gold-H training time