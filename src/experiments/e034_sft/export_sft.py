#!/usr/bin/env python3
"""e034: export SFT training data from SParC train. Two variants sharing one exporter:

  B0 (gold-history / short-horizon): each turn's history = GOLD previous responses. Target = gold
     SQL rendered in the structured plan. This is the SOTA-floor baseline (what everyone does;
     table's "Short-Horizon SFT").

  B1 (predicted-history / error-recovery): history = the MODEL'S OWN previous responses from the
     e024 train run (often wrong). Target = gold SQL. Teaches "produce the correct current-turn SQL
     even from a corrupted history" — the exposure-bias / cascade gap that short-horizon gold SFT
     structurally cannot close (this is the +3.9pp short->long gap in the reference table). Uses our
     unique asset: the model's own mined wrong histories.

Both emit chat-messages JSONL (system/user/assistant), prompt built by the SAME StructuredPrompter
used at inference, so train and test see identical formatting. Assistant target = a structured plan
ending in `SQL: <gold>` so the trained model keeps the +1.17pp plan behaviour.

Usage:
  PYTHONPATH=src:. python src/experiments/e034_sft/export_sft.py --variant b0
  PYTHONPATH=src:. python src/experiments/e034_sft/export_sft.py --variant b1
"""
import argparse
import json
import os
import re
import sys

THINK_RE = re.compile(r'(?is)<think>.*?</think>\s*')


def strip_think(resp):
    """B1 history must match the no-think plan format the SFT model produces at inference; keep the
    (possibly wrong) plan, drop the CoT. Preserves the 'corrupted history' signal, fixes the format
    mismatch between B1's training history (e024 was think-heavy) and no-think inference."""
    if not resp:
        return resp
    r = THINK_RE.sub('', resp)
    r = re.sub(r'(?is)^.*</think>\s*', '', r)   # unclosed think -> keep tail
    return r.strip()

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))

from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.data.loader import load_dialogues
from mtsql.state import sql_state as S

OUT_DIR = 'src/experiments/e034_sft/data'


def gold_plan(gold_sql, prev_gold_sql):
    """Render gold SQL as the structured plan target (matches StructuredPrompter's assistant format
    so SFT reinforces the plan-then-SQL behaviour rather than fighting it)."""
    st = S.extract(gold_sql)
    tabs = ', '.join(st.tables) if st.tables else '-'
    if st.agg == 'count':
        need = 'quantity (count)'
    elif st.sel_star:
        need = 'whole-entity'
    else:
        need = f"attrs ({', '.join(st.sel_cols) if st.sel_cols else '-'})"
    op = 'REFINE' if prev_gold_sql else 'SCRATCH'
    links = tabs
    proj = '* (whole entity)' if st.sel_star else (', '.join(st.sel_cols) or 'COUNT')
    return (f'INTENT: {need}\nOPERATION: {op}\nLINK: tables=[{links}]\n'
            f'PROJECTION: {proj}\nSQL: {gold_sql}')


def load_model_history(run_dir):
    """{(dialog_id, turn_id): model_response_text} from a run's traces (for B1 predicted history)."""
    h = {}
    p = f'{run_dir}/traces.jsonl'
    if not os.path.exists(p):
        return h
    for l in open(p, encoding='utf-8'):
        t = json.loads(l)
        h[(str(t['dialog_id']), t['turn_id'])] = t.get('response') or ''
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', choices=['b0', 'b1'], default='b0')
    ap.add_argument('--model_run', default='src/runs/e024_train_mining',
                    help='b1: run whose predicted history to use as (corrupted) context')
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    cfg = RunConfig.from_yaml('src/configs/e017_think_qwen.yaml')
    cfg.run_name = 'e034_export'
    os.makedirs(cfg.run_dir, exist_ok=True)
    prompter = make_prompter(cfg)
    train = load_dialogues('sparc', 'train')
    mh = load_model_history(a.model_run) if a.variant == 'b1' else {}

    out = os.path.join(OUT_DIR, f'sft_{a.variant}.jsonl')
    n = 0
    with open(out, 'w', encoding='utf-8') as f:
        for i, dlg in enumerate(train):
            db = dlg['database_id']
            inter = dlg['interaction']
            # build the running history in the chosen mode
            hist = []
            for j, turn in enumerate(inter):
                # prompt = system + demos + schema + history-so-far + current question
                built = prompter.build(db, hist + [{'utterance': turn['utterance']}])
                prev_gold = inter[j - 1]['query'] if j > 0 else None
                target = gold_plan(turn['query'], prev_gold)
                msgs = built + [{'role': 'assistant', 'content': target}]
                f.write(json.dumps({'messages': msgs, 'db_id': db,
                                    'dialog_id': i, 'turn_id': j}, ensure_ascii=False) + '\n')
                n += 1
                # advance history: B0 uses gold plan; B1 uses the model's own (possibly wrong) response
                if a.variant == 'b1':
                    carried = strip_think(mh.get((str(i), j))) or target
                else:
                    carried = target
                hist.append({'utterance': turn['utterance'], 'query': carried})
    print(f'wrote {n} SFT examples -> {out}  (variant={a.variant})')
    # quick sanity: show one
    ex = json.loads(open(out, encoding='utf-8').readline())
    print(f'  example: {len(ex["messages"])} messages; '
          f'target head: {ex["messages"][-1]["content"][:80]!r}')


if __name__ == '__main__':
    main()
