#!/usr/bin/env python3
"""e041 Stage-A corpus builder (NO training here — build + data-card + audit only).

Spec (user 2026-07-26):
 - think-eligible union capped at <=2431 (mining+e014+e020 think configs); e005/e008a SQL-only
   increments (50) NOT counted into the think corpus.
 - Build THREE manifests:
     A-P-THINK : pred-H prompt + <think>+structured+SQL target      (MAIN arm)
     A-P-SQL   : STRICTLY same prompt, target = SQL only             (isolates the think target)
     A-G-THINK : gold-H prompt (history=_gold_plan of prior GOLD) + same think target + consistency flag
 - Source priority mining > e020 > e014 (mining = proper STaR; e020/e014 = RAG-distillation, tagged
   SEPARATELY, never conflated). All prompts are PLAIN structured (no retrieval demos) to match the
   deployed bare think model; provenance is a target tag, not a prompt difference.
 - pred-H history MUST come from ONE source config (its own prior committed responses).
 - Count UNIQUE dirty-recovery; EXCLUDE unidentifiable dirty history (prev pred exec-error / empty /
   unparseable -> the polluted context carries no usable referent).
 - Length measured by FULL-SEQUENCE tokens (prompt+target via chat template); NO think-char truncation
   (over-length are FILTERED, reported at several thresholds).
 - Emit data card + 100-example stratified quality audit.

Usage: PYTHONPATH=src:. /home/fxy/software/miniconda3/envs/CoE-SQL/bin/python \
          src/experiments/e041_think_star/build_stageA.py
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

OUT = 'src/experiments/e041_think_star'
TOK_PATH = '/data/fxy/models/qwen3-8b'
# source priority: mining (proper STaR) first, then RAG-distillation configs
SOURCES = [('e024_train_mining', 'mining', 'proper-STaR'),
           ('e038b_train_e020', 'e020', 'RAG-distill'),
           ('e031_e014_train', 'e014', 'RAG-distill')]
TH = re.compile(r'<think>(.*?)</think>', re.S)
SQL_LINE = re.compile(r'(?im)^\s*SQL\s*:\s*(SELECT.+?)\s*$')


def think_of(resp):
    m = TH.search(resp or '')
    return (m.group(1).strip() if m else None)


def clean_target(resp, pred_sql):
    """keep the response as generated but guarantee the FINAL SQL == the (correct) post-processed
    pred_sql (value-snap etc. may have changed it); returns the corrected target text or None."""
    if not resp or '<think>' not in resp or '</think>' not in resp:
        return None
    if SQL_LINE.search(resp):
        return SQL_LINE.sub(f'SQL: {pred_sql}', resp, count=1).strip()
    return (resp.rstrip() + f'\nSQL: {pred_sql}').strip()


def is_degenerate(think, question):
    if think is None or len(think) < 100:
        return True
    q = re.sub(r'\W+', '', (question or '').lower())
    t = re.sub(r'\W+', '', think.lower())
    return q and t == q                       # think is just the question restated


def gold_plan(sql):
    from mtsql.state import sql_state as S
    st = S.extract(sql)
    if st.agg == 'count':
        need = 'quantity (count)'
    elif st.sel_star:
        need = 'whole-entity'
    else:
        need = f"attrs ({', '.join(st.sel_cols) if st.sel_cols else '-'})"
    tabs = ', '.join(st.tables) if st.tables else '-'
    proj = '* (whole entity)' if st.sel_star else (', '.join(st.sel_cols) or 'COUNT')
    return (f'INTENT: {need}\nOPERATION: SCRATCH\nLINK: tables=[{tabs}]\n'
            f'PROJECTION: {proj}\nSQL: {sql}')


def degenerate_prev(prev):
    """unidentifiable dirty history: prev pred is exec-error / empty / unparseable."""
    ex = prev.get('exec') or {}
    if ex.get('status') != 'ok' or ex.get('n_rows', 0) == 0:
        return True
    from mtsql.state import sql_state as S
    return not S.extract(prev.get('pred_sql', '')).parsed


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l)
            d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(TOK_PATH)
    from mtsql.gen.structured import StructuredPrompter
    cfg = SimpleNamespace(dataset='sparc', model='Qwen3-8B', api_key='dummy',
                          base_url='http://localhost:8017/v1', run_dir=f'{OUT}/_pm',
                          prompt_mode='structured', history_mode='response', structured_demos=True,
                          component_edit=False, rolestate=False, multiplicity_rule=False,  # match e017 baseline exactly
                          schema_mode='ddl', transition_k=0, proj_conv=False)
    os.makedirs(f'{OUT}/_pm', exist_ok=True)
    prompter = StructuredPrompter(cfg)

    runs = {tag: load(run) for run, tag, _ in SOURCES}
    provtag = {tag: prov for _, tag, prov in SOURCES}
    keys = sorted(runs['mining'].keys(), key=lambda k: (int(k[0]), k[1]))

    # ---- select ONE source per turn (priority), building the pred-H history from that config ----
    apthink, apsql, agthink = [], [], []
    stat = Counter()
    prov_count = Counter()
    dirty_keys = set()
    excl_unident = 0
    tok_lens = []
    for k in keys:
        d, t = k
        chosen = None
        for run, tag, prov in SOURCES:
            r = runs[tag]
            row = r.get(k)
            if row is None:
                continue
            if not ex_correct(row['pred_sql'], row['gold'], row['db_id']):
                continue
            th = think_of(row['response'])
            if is_degenerate(th, row['question']):
                continue
            # need all prior turns 0..t-1 present in THIS config (pred-H history integrity)
            if any((d, j) not in r for j in range(t)):
                continue
            chosen = (tag, prov, r, row)
            break
        if chosen is None:
            continue
        tag, prov, r, row = chosen
        stat['eligible'] += 1

        # dirty-recovery + unidentifiable exclusion (uses chosen config's own prev)
        is_dirty = False
        if t > 0:
            prev = r[(d, t - 1)]
            if not ex_correct(prev['pred_sql'], prev['gold'], prev['db_id']):
                is_dirty = True
                if degenerate_prev(prev):
                    excl_unident += 1
                    stat['excluded_unident'] += 1
                    continue                      # drop: input not identifiable
        if is_dirty:
            dirty_keys.add(k)

        db = row['db_id']
        # pred-H interaction (this config's own prior responses as carried history)
        inter_p = [{'utterance': r[(d, j)]['question'], 'query': r[(d, j)]['response']}
                   for j in range(t)] + [{'utterance': row['question']}]
        msgs_p = prompter.build(db, inter_p)
        target = clean_target(row['response'], row['pred_sql'])
        if target is None:
            stat['no_target'] += 1
            continue
        # full-sequence token length (prompt + assistant target)
        full = msgs_p + [{'role': 'assistant', 'content': target}]
        L = len(tok.apply_chat_template(full, tokenize=True, add_generation_prompt=False))
        tok_lens.append(L)

        meta = {'dialog_id': d, 'turn_id': t, 'db_id': db, 'source': tag, 'provenance': prov,
                'dirty_recovery': is_dirty, 'first_turn': t == 0, 'seq_tokens': L}
        apthink.append({'messages': msgs_p, 'target': target, **meta})
        apsql.append({'messages': msgs_p, 'target': row['pred_sql'], **meta})
        prov_count[prov] += 1

        # gold-H arm: history = _gold_plan(prior GOLD), same think target; flag consistency
        prior_consistent = all(ex_correct(r[(d, j)]['pred_sql'], r[(d, j)]['gold'], r[(d, j)]['db_id'])
                               for j in range(t))
        inter_g = [{'utterance': r[(d, j)]['question'], 'query': gold_plan(r[(d, j)]['gold'])}
                   for j in range(t)] + [{'utterance': row['question']}]
        msgs_g = prompter.build(db, inter_g)
        agthink.append({'messages': msgs_g, 'target': target, 'gold_consistent': prior_consistent, **meta})

    # ---- write manifests ----
    for name, data in [('A-P-THINK', apthink), ('A-P-SQL', apsql), ('A-G-THINK', agthink)]:
        with open(f'{OUT}/{name}.jsonl', 'w', encoding='utf-8') as f:
            for e in data:
                f.write(json.dumps(e, ensure_ascii=False) + '\n')

    # ---- data card ----
    def pct(p):
        xs = sorted(tok_lens)
        return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0
    card = []
    card.append(f'# e041 Stage-A DATA CARD  (built {len(apthink)} examples)\n')
    card.append(f'think-eligible selected turns: {len(apthink)} (cap 2431; e005/e008a SQL-only NOT counted)')
    card.append(f'excluded (unidentifiable dirty history): {excl_unident}')
    card.append(f'unique dirty-recovery turns kept: {len(dirty_keys)}')
    card.append(f'\nprovenance (source of the TARGET trace):')
    for prov, c in prov_count.most_common():
        card.append(f'  {prov:14s}: {c}  ({100*c/len(apthink):.0f}%)')
    card.append(f'\nfull-sequence token length (prompt+target):')
    card.append(f'  p50={pct(.5)}  p90={pct(.9)}  p95={pct(.95)}  max={max(tok_lens) if tok_lens else 0}')
    for thr in (2048, 3072, 4096, 6144, 8192):
        over = sum(1 for L in tok_lens if L > thr)
        card.append(f'  > {thr}: {over} ({100*over/len(tok_lens):.0f}%) would be filtered at max_seq={thr}')
    card.append(f'\nturn position: first={sum(e["first_turn"] for e in apthink)}  '
                f'followup={sum(not e["first_turn"] for e in apthink)}')
    gc = sum(e['gold_consistent'] for e in agthink)
    card.append(f'A-G-THINK gold-consistent (prior preds all correct, think matches gold-H context): '
                f'{gc}/{len(agthink)} ({100*gc/len(agthink):.0f}%); the rest are think/context MISMATCH '
                f'(pred-H think paired with gold-H prompt) -> flagged, decide at gold-H training time')
    open(f'{OUT}/DATA_CARD.md', 'w', encoding='utf-8').write('\n'.join(card))
    print('\n'.join(card))

    # ---- 100-example stratified audit (by provenance x dirty x length-bucket) ----
    strata = defaultdict(list)
    for i, e in enumerate(apthink):
        lb = 'S' if e['seq_tokens'] < pct(.5) else ('M' if e['seq_tokens'] < pct(.9) else 'L')
        strata[(e['provenance'], e['dirty_recovery'], lb)].append(i)
    audit = []
    per = max(1, 100 // max(1, len(strata)))
    for key, idxs in strata.items():
        for i in idxs[:per]:
            e = apthink[i]
            audit.append({'stratum': key, 'dialog_turn': f'{e["dialog_id"]}-{e["turn_id"]}',
                          'source': e['source'], 'seq_tokens': e['seq_tokens'],
                          'question': e['messages'][-1]['content'][-200:], 'target': e['target']})
    with open(f'{OUT}/AUDIT_100.jsonl', 'w', encoding='utf-8') as f:
        for a in audit[:100]:
            f.write(json.dumps(a, ensure_ascii=False) + '\n')
    print(f'\naudit sample written: {min(100, len(audit))} examples across {len(strata)} strata -> {OUT}/AUDIT_100.jsonl')


if __name__ == '__main__':
    main()
