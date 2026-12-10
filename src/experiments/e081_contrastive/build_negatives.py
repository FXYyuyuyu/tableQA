#!/usr/bin/env python3
"""e081 step 40a: mine NEGATIVE EXAMPLES from the TRAIN split.

The retrieval channel's candidates share their errors (61.3% error agreement) because the model
misreads the question the same way regardless of which examples it is shown. A negative example
attacks a different surface: instead of showing more of what to do, it shows what NOT to do, taken
from the model's OWN failures on TRAIN (never dev - dev DBs and train DBs are disjoint).

For every train turn the model got EXECUTION-wrong, record (question, wrong SQL, gold SQL, op type)
and a one-line structural diagnosis of the difference. Output: negatives.jsonl
"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from t2sql.genutil import ex_correct
from mtsql.planning.transition import classify_op


def clauses(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    m = re.search(r' select (.*?) from ', s)
    return dict(proj=re.sub(r'\s+', '', m.group(1)) if m else '',
                tabs=frozenset(re.findall(r'\b(?:from|join)\s+([a-z_][a-z0-9_]*)', s)),
                njoin=s.count(' join '), nest=s.count('select') > 1,
                agg=frozenset(re.findall(r'\b(count|sum|avg|min|max)\s*\(', s)),
                grp=bool(re.search(r'\bgroup by\b', s)), whr=bool(re.search(r'\bwhere\b', s)),
                ordb=bool(re.search(r'\border by\b', s)), lim=bool(re.search(r'\blimit\b', s)),
                dist='distinct' in s)


def diagnose(pred, gold):
    p, g = clauses(pred), clauses(gold)
    d = []
    if p['proj'] != g['proj']: d.append('selected the wrong columns')
    if p['tabs'] != g['tabs']: d.append('used the wrong set of tables')
    elif p['njoin'] != g['njoin']: d.append('wrong number of joins')
    if p['agg'] != g['agg']: d.append('wrong aggregate function')
    if p['grp'] != g['grp']: d.append('GROUP BY missing or spurious')
    if p['whr'] != g['whr']: d.append('filter condition missing or spurious')
    if p['nest'] != g['nest']: d.append('subquery missing or spurious')
    if p['ordb'] != g['ordb'] or p['lim'] != g['lim']: d.append('wrong ORDER BY / LIMIT')
    if p['dist'] != g['dist']: d.append('DISTINCT missing or spurious')
    return '; '.join(d) or 'differs in details'


def work(t):
    try:
        ok = ex_correct(t['pred_sql'], t['gold'], t['db_id'])
    except Exception:
        return None
    if ok: return None
    if not (t.get('pred_sql') or '').strip(): return None
    return {'dialog_id': t['dialog_id'], 'turn_id': t['turn_id'], 'db_id': t['db_id'],
            'question': t['question'], 'wrong': t['pred_sql'], 'gold': t['gold'],
            'op': classify_op(t['question']), 'why': diagnose(t['pred_sql'], t['gold'])}


def main():
    src = 'src/runs/e024_train_mining/traces.jsonl'
    T = [json.loads(l) for l in open(src, encoding='utf-8') if l.strip()]
    print(f'train 轨迹 {len(T)} 条,按执行判定筛真错...', flush=True)
    out = []
    with ProcessPoolExecutor(max_workers=int(os.environ.get('W', '20'))) as ex:
        for i, rec in enumerate(ex.map(work, T, chunksize=8)):
            if rec: out.append(rec)
            if (i+1) % 500 == 0: print(f'  {i+1}/{len(T)}  已收 {len(out)}', flush=True)
    p = 'src/experiments/e081_contrastive/negatives.jsonl'
    with open(p, 'w', encoding='utf-8') as f:
        for r in out: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'\n执行判定为错的 train 轮: {len(out)}/{len(T)} = {100*len(out)/len(T):.1f}%')
    print('按操作类型:', dict(Counter(r['op'] for r in out).most_common()))
    print('按错误类型 top8:')
    for k, v in Counter(r['why'] for r in out).most_common(8):
        print(f'  {k:40s} {v}')
    print(f'已存 {p}')


if __name__ == '__main__':
    main()
