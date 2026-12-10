# e332: Database-repair corroboration gate

## Question and frozen rules

Can the existing R1/R2/R4 candidate repairs be made safer by requiring independent candidate support, without giving a source more than one vote?

Three arms were compared on the same candidate pools and selector:

- **none**: use the original SQL (after CAST normalization).
- **all**: apply the existing R1/R2/R4 repair to each source.
- **corroborated**: accept a repair only when its execution signature on the original database matches at least one other source's *unrepaired* SQL; otherwise retain the original.

An exploratory second rule, defined after observing the first gate, accepts a repair only when the repaired signature has strictly more support from other raw sources than the original signature. It is not confirmatory.

The selector used the three e326 keys (`UGROUND`, `NOJ2`, `IXPREF`), no pruning, and the route candidate already present in the cache. Every source contributes at most one candidate. No gold labels are used by either gate.

## Pools and results

Each cell is `QM / IM`; EX and TS are scored separately. The table gives `QM-TS / IM-TS` and `QM-EX / IM-EX`.

| Pool | Arm | QM-TS / IM-TS | QM-EX / IM-EX |
|---|---|---:|---:|
| CoSQL train | No repair | 69.58 / 44.50 | 76.43 / 53.83 |
|  | All repairs | **70.31 / 44.83** | **77.21 / 54.33** |
|  | Corroborated | 70.21 / **45.00** | 77.11 / **54.50** |
|  | Support-gain | 69.68 / 44.67 | 76.58 / 54.00 |
| SParC train | No repair | 73.64 / 51.90 | 78.26 / 59.29 |
|  | All repairs | **74.05 / 52.86** | **78.75 / 60.24** |
|  | Corroborated | **74.05 / 52.86** | **78.75 / 60.24** |
|  | Support-gain | 73.80 / 52.38 | 78.43 / 59.52 |
| CoSQL dev | No repair | 68.22 / 38.57 | 75.07 / 49.49 |
|  | All repairs | **69.41 / 38.91** | **76.56 / 50.51** |
|  | Corroborated | 68.72 / 38.23 | 75.67 / 49.49 |
|  | Support-gain | 68.32 / 38.57 | 75.17 / 49.49 |
| SParC dev | No repair | 73.90 / 53.79 | 77.89 / 59.72 |
|  | All repairs | **75.39 / 55.21** | **79.38 / 61.14** |
|  | Corroborated | 74.81 / 54.74 | 78.72 / 60.66 |
|  | Support-gain | 74.15 / 54.03 | 78.14 / 59.95 |

### Gate versus all repairs on dev

Changes are percentage points. Dialogue-paired bootstrap uses 5,000 resamples.

| Pool / gate | Δ QM-TS / IM-TS | Δ QM-EX / IM-EX | IM delta 95% CI (TS / EX) | Turn wins/losses (TS / EX) |
|---|---:|---:|---:|---:|
| CoSQL / Corroborated | −0.70 / −0.68 | −0.89 / −1.02 | [−1.71, 0.00] / [−2.39, 0.00] | 0/7; 0/9 |
| CoSQL / Support-gain | −1.09 / −0.34 | −1.39 / −1.02 | [−1.37, 0.68] / [−2.73, 0.34] | 1/12; 1/15 |
| SParC / Corroborated | −0.58 / −0.47 | −0.67 / −0.47 | [−1.18, 0.00] / [−1.18, 0.00] | 1/8; 1/9 |
| SParC / Support-gain | −1.25 / −1.18 | −1.25 / −1.18 | [−2.37, −0.24] / [−2.37, −0.24] | 1/16; 1/16 |

The corroborated gate accepted 104/231 changed sources on CoSQL dev and 115/234 on SParC dev. The stricter support-gain gate accepted only 37/231 and 64/234. Neither gate improved dev EX or TS over applying all repairs. In CoSQL dev, the simple gate's changed final answers were all regressions against all-repair.

## Conclusion

**Reject both gates.** Independent raw-candidate support is not a reliable test of whether a database repair is valid. It withholds many useful R1/R2/R4 changes; the stricter rule is worse. The best tested policy remains the existing high-precision repair package, with one vote per source. The experiment does not justify a new contribution based on repair corroboration.

It also does **not** establish SOTA. These are selector-layer results before the downstream e286 representative rewrite and final W13 post-processing, so they are not a replacement for the official deployed-stack score. In the e326 official comparison, CoSQL IM-TS is 39.60 versus Rose-SQL 8B at 41.30 (−1.70 pp); SParC IM-EX is 62.10 versus 62.56 (−0.46 pp). Neither gate closes those gaps.

## Reproduction

```bash
NP=12 /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python \
  src/experiments/e332_repair_corroboration/run.py
```

`results.json` contains the per-pool metrics and bootstrap details; `PREREG.md` records the frozen gate and labels the second rule exploratory. The run makes no model/API calls.
