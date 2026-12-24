# Paired history experiment

The private condition uses the original six Table 4 trajectories. The shared condition begins with the same six first-turn responses. At each turn the representative of the largest successful execution group before repair supplies the SQL and response for the next history. Ties follow private chain order. If no query executes, each chain uses its own prefix. The shared generator only reuses a response with the same dataset, dialogue, turn, chain, question, database and full SQL/response history. Reused responses from other runs are parsed again with the main extraction and literal alignment policies. Unmatched histories require Qwen3-8B generation. Neither condition invokes arbitration.

Run from the repository root with two Qwen3-8B endpoints on ports 8017 and 8018 (serve.sh 0 and serve.sh 1). The generation script resumes completed dialogue files. Use a clean output directory if changing any generation setting.

```sh
. src/experiments/e552_scale/env.sh
w=src/experiments/e558_history
for ds in sparc cosql; do MTSQL_VALUE_SNAP_POLICY=legacy python "$w/audit.py" "$ds"; done
bash "$w/generate.sh"
python "$w/score.py"
python "$w/report.py"
```

The audit checks extraction against each main-run trajectory. The report requires the private condition to reproduce the six candidate correctness labels, final SQL and all turn metrics in the main experiment. It checks every shared prefix fingerprint and both first-turn scores. Results use only the six private strategies and the same final selector in each condition.
