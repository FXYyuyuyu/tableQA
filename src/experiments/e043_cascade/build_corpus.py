#!/usr/bin/env python3
"""e043 paired-rollout cascade-recovery corpus (user's design, 2026-07-28).

Pairs the SAME train turn under clean (gold-H) vs corrupt (pred-H) history. The target is ALWAYS the
model's OWN correct think+SQL produced under CLEAN history (on-distribution, not gold-form -> avoids
the EM-inflation / form-not-semantics trap). Three classes:

  RECOVERY  (clean✓ corrupt✗): the cascade-tax turn think-STaR EXCLUDED. Train pair =
            (corrupt-history prompt, target=clean correct think+SQL). THE core signal.
  INVARIANCE(clean✓ corrupt✓): reinforce history-invariance (corrupt prompt -> clean target).
  CLEAN-ANCHOR (clean✓, gold-H prompt -> clean target): keep gold-H strong (anti-collapse, G1).
  SKIP      (clean✗): capability issue, not cascade -> excluded.

Usage: PYTHONPATH=src:. .../python src/experiments/e043_cascade/build_corpus.py
"""
import json
import os
import re
import sys
from collections import defaultdict, Counter
from types import SimpleNamespace

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
from t2sql.genutil import ex_correct
from t2sql import executor


def fast_correct(pred, gold, db):
    """fast single-DB denotation match (main db, cached) — proxy for test-suite; ~10x faster."""
    a = executor.run(pred or '', db)
    b = executor.run(gold, db)
    return a.status == 'ok' and b.status == 'ok' and sorted(a.rows) == sorted(b.rows)

OUT = 'src/experiments/e043_cascade'
TOK = '/data/fxy/models/qwen3-8b'
SQL_LINE = re.compile(r'(?im)^\s*SQL\s*:\s*(SELECT.+?)\s*$')


def clean_target(resp, correct_sql):
    if not resp or '<think>' not in resp or '</think>' not in resp:
        return None
    if SQL_LINE.search(resp):
        return SQL_LINE.sub(f'SQL: {correct_sql}', resp, count=1).strip()
    return (resp.rstrip() + f'\nSQL: {correct_sql}').strip()


def gold_plan(sql):
    from mtsql.state import sql_state as S
    st = S.extract(sql)
    need = ('quantity (count)' if st.agg == 'count' else 'whole-entity' if st.sel_star
            else f"attrs ({', '.join(st.sel_cols) if st.sel_cols else '-'})")
    tabs = ', '.join(st.tables) if st.tables else '-'
    proj = '* (whole entity)' if st.sel_star else (', '.join(st.sel_cols) or 'COUNT')
    return f'INTENT: {need}\nOPERATION: SCRATCH\nLINK: tables=[{tabs}]\nPROJECTION: {proj}\nSQL: {sql}'


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def main():
    from mtsql.gen.structured import StructuredPrompter
    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='x', base_url='x',
                          run_dir=f'{OUT}/_pm', prompt_mode='structured', history_mode='response',
                          structured_demos=True, component_edit=False, rolestate=False,
                          multiplicity_rule=False, schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs(f'{OUT}/_pm', exist_ok=True)
    pm = StructuredPrompter(cfg)

    clean = load('e043_roll_gold')          # gold-H (history = _gold_plan)
    corrupt = load('e043_roll_predicted')   # pred-H (history = own responses)
    by_dlg_c = defaultdict(dict)
    for (d, t), r in corrupt.items():
        by_dlg_c[d][t] = r

    ex, stat = [], Counter()
    for k in sorted(clean, key=lambda k: (int(k[0]), k[1])):
        d, t = k
        cl = clean[k]
        co = corrupt.get(k)
        if co is None:
            continue
        cl_ok = fast_correct(cl['pred_sql'], cl['gold'], cl['db_id'])
        if not cl_ok:
            stat['skip_clean_wrong'] += 1
            continue
        co_ok = fast_correct(co['pred_sql'], co['gold'], co['db_id'])
        cls = 'invariance' if co_ok else 'recovery'
        stat[cls] += 1
        target = clean_target(cl['response'], cl['pred_sql'])
        if target is None:
            stat['no_target'] += 1
            continue
        db = cl['db_id']

        # need all prior turns present in BOTH rollouts for prompt reconstruction
        if any((d, j) not in clean or (d, j) not in corrupt for j in range(t)):
            stat['missing_prior'] += 1
            continue

        # CLEAN-ANCHOR pair: gold-plan history -> clean target (keeps gold-H strong)
        inter_clean = [{'utterance': clean[(d, j)]['question'], 'query': gold_plan(clean[(d, j)]['gold'])}
                       for j in range(t)] + [{'utterance': cl['question']}]
        msgs_clean = pm.build(db, inter_clean)
        # CORRUPT pair: model's own predicted history -> clean target (the cascade signal)
        inter_cor = [{'utterance': corrupt[(d, j)]['question'], 'query': corrupt[(d, j)]['response']}
                     for j in range(t)] + [{'utterance': co['question']}]
        msgs_cor = pm.build(db, inter_cor)

        for tag, msgs in [('clean_anchor', msgs_clean), (cls, msgs_cor)]:
            ex.append({'messages': msgs, 'target': target, 'dialog_id': d, 'turn_id': t,
                       'db_id': db, 'kind': tag})   # length filtering happens in train_star.py at max_seq

    os.makedirs(OUT, exist_ok=True)
    with open(f'{OUT}/corpus.jsonl', 'w', encoding='utf-8') as f:
        for e in ex:
            f.write(json.dumps(e, ensure_ascii=False) + '\n')
    kc = Counter(e['kind'] for e in ex)
    print(f'=== e043 paired-rollout corpus ({len(ex)} examples) ===')
    print(f'turn classes: recovery={stat["recovery"]} invariance={stat["invariance"]} '
          f'skip(clean-wrong)={stat["skip_clean_wrong"]}')
    print(f'example kinds: {dict(kc)}')
    print(f'  recovery pairs (corrupt->clean, THE signal): {kc.get("recovery",0)}')
    with open(f'{OUT}/DATA_CARD.md', 'w') as f:
        f.write(f'e043 paired-rollout corpus: {len(ex)} ex; recovery={stat["recovery"]} '
                f'invariance={stat["invariance"]} clean-anchor={kc.get("clean_anchor",0)}; '
                f'skip(clean-wrong)={stat["skip_clean_wrong"]}\n')


if __name__ == '__main__':
    main()
