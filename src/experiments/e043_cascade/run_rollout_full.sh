#!/bin/bash
# Incremental rollout to full 3034 dialogs: RESUMES into existing e043_roll_{gold,predicted}
# (traces.is_done skips the 1000 already generated), producing dialogs 1000-3033. NO rm.
cd /data/fxy/workspace/text2sql-multiturn-GPT
LOG=log_e043_roll_full.txt; echo "=== full rollout start $(date) ===" > $LOG
for hs in gold predicted; do
  PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python -m mtsql \
    --config src/configs/e043_roll_${hs}.yaml --run_name e043_roll_${hs} >> $LOG 2>&1
  echo "=== ${hs} full rollout done: $(wc -l < src/runs/e043_roll_${hs}/traces.jsonl) turns ===" >> $LOG
done
echo "E043 FULL ROLLOUT DONE $(date)" >> $LOG
