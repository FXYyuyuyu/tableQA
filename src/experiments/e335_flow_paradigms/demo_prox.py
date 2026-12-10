#!/usr/bin/env python3
"""e335 诊断(零 GPU):subgoal 带示例版单链增益 train +2.6~3.8、dev 仅 +0.7~0.8,查示例与当前 gold 的接近度是否 train 偏高。
按 _fl_demos 同样的检索(train 同库排除)重放每轮 4 例，量:骨架相同(skeletonize)、表名集合相同(近亲库信号)、SQL 逐字相同(去大小写空白);
再按"有骨架相同示例"分层报 dm − th 单链增益(错→对 / 对→错)。用法:demo_prox.py <sparc|cosql> <train|dev>"""
import os, sys, re, json
from collections import defaultdict
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path[:0] = ['.', 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
import mtsql.planning.transition as TR
import sqlglot
from sqlglot import exp
ds, sp = sys.argv[1], sys.argv[2]
E = 'src/experiments/e335_flow_paradigms'
if sp == 'train':
    sys.path.insert(0, 'src/experiments/e326_cosql_train_mirror')
    from slot_swap import labeled
    pre = {'sparc': 'e335s_', 'cosql': 'e335t_'}[ds]
    lab = {v: [t['cands'][0]['ok'] for t in labeled(ds, [pre + 'subgoal_' + v] * 8, 'e334_' + pre + 'subgoal_' + v)] for v in ('th', 'dm')}
    T = labeled(ds, [pre + 'subgoal_dm'] * 8, 'e334_' + pre + 'subgoal_dm')
    cfg = RunConfig.from_yaml(f'{E}/cfg/' + {'sparc': 's_subgoal_dm_a.yaml', 'cosql': 'c_subgoal_dm.yaml'}[ds])
else:
    sys.path.insert(0, 'src/experiments/e331_divergence_repair')
    from diag import labels, prep
    DSN = {'sparc': 'SParC', 'cosql': 'CoSQL'}[ds]
    T = json.load(open(f'src/experiments/e273_select_train/cache_dev_{"e329cr" if ds == "cosql" else "e329sr"}.json'))
    pre = {'sparc': 'e335sd_', 'cosql': 'e335cd_'}[ds]
    lab = {}
    for v in ('th', 'dm'):
        tr = {(str(t['dialog_id']), str(t['turn_id'])): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{pre}subgoal_{v}/traces.jsonl'))}
        P = [prep(tr[(str(t['did']), str(t['tid']))], t['db'])[0] for t in T]
        L = labels(f'{DSN} dev', {(s, t['gold'], t['db']) for s, t in zip(P, T)})
        lab[v] = [bool(s) and L.get((s, t['gold'], t['db']), False) for s, t in zip(P, T)]
    cfg = RunConfig.from_yaml(f'{E}/cfg/' + {'sparc': 'sd_subgoal_dm_a.yaml', 'cosql': 'cd_subgoal_dm.yaml'}[ds])
pr = make_prompter(cfg); ix = pr._tindex
norm = lambda s: ' '.join(re.sub(r'\s+', ' ', (s or '').lower()).split())
tok = lambda s: set(re.findall(r'[a-z0-9]+', (s or '').lower()))
QJ = lambda a, b: len(tok(a) & tok(b)) / max(1, len(tok(a) | tok(b)))


def tabs(sql):
    try: return frozenset(t.name.lower() for t in sqlglot.parse_one(sql, read='sqlite').find_all(exp.Table))
    except Exception: return frozenset()


qs = defaultdict(dict)
for i, t in enumerate(T): qs[str(t['did'])][int(t['tid'])] = t['q']
R = []
for i, t in enumerate(T):
    TR._TLS.exclude_db = t['db'] if sp == 'train' else None
    j = int(t['tid']); q = t['q']
    ex = ix.retrieve(q, 4, prev_q=qs[str(t['did'])][j - 1]) if j > 0 else ix.retrieve_first(q, 4)
    g = t['gold']; sk = TR.skeletonize(g); tb = tabs(g)
    R.append(dict(first=j == 0, n=len(ex), skel=any(TR.skeletonize(e['cur_sql']) == sk for e in ex),
                  tab=any(tabs(e['cur_sql']) == tb for e in ex), same=any(norm(e['cur_sql']) == norm(g) for e in ex),
                  qsk=max([QJ(q, e['cur_q']) for e in ex if TR.skeletonize(e['cur_sql']) == sk] or [-1])))
TR._TLS.exclude_db = None
print(f'######## {ds} {sp} {len(R)} 轮(示例 4 例/轮)', flush=True)
for part, sel in (('全部', lambda r: True), ('首轮', lambda r: r['first']), ('追问', lambda r: not r['first'])):
    idx = [k for k, r in enumerate(R) if sel(r)]; n = max(1, len(idx))
    print(f'  {part}(n={len(idx)}):有骨架相同示例 {100 * sum(R[k]["skel"] for k in idx) / n:.1f}% | 表名集合相同 {100 * sum(R[k]["tab"] for k in idx) / n:.1f}%'
          f' | SQL 逐字相同 {100 * sum(R[k]["same"] for k in idx) / n:.1f}% | 无示例 {100 * sum(R[k]["n"] == 0 for k in idx) / n:.1f}%', flush=True)
for key, nm in (('skel', '骨架相同'), ('tab', '表名相同')):
    for v in (True, False):
        idx = [k for k, r in enumerate(R) if r[key] == v]; n = max(1, len(idx))
        w = sum(lab['dm'][k] and not lab['th'][k] for k in idx); l = sum(lab['th'][k] and not lab['dm'][k] for k in idx)
        print(f'  {"有" if v else "无"}{nm}示例(n={len(idx)}):th {100 * sum(lab["th"][k] for k in idx) / n:.1f} → dm {100 * sum(lab["dm"][k] for k in idx) / n:.1f}'
              f'(错→对 {w} / 对→错 {l},净 {100 * (w - l) / n:+.1f})', flush=True)
# 骨架相同示例的问句词 Jaccard 分层(近乎同问 = 模板复用)
for lo, hi, nm in ((0.6, 1.01, '≥0.6'), (0.4, 0.6, '0.4–0.6'), (0.0, 0.4, '<0.4'), (-2, 0, '无骨架相同')):
    idx = [k for k, r in enumerate(R) if lo <= r['qsk'] < hi]; n = max(1, len(idx))
    w = sum(lab['dm'][k] and not lab['th'][k] for k in idx); l = sum(lab['th'][k] and not lab['dm'][k] for k in idx)
    print(f'  骨架相同示例问句相似 {nm}(n={len(idx)}, {100 * len(idx) / len(R):.1f}%):th {100 * sum(lab["th"][k] for k in idx) / n:.1f} → dm {100 * sum(lab["dm"][k] for k in idx) / n:.1f}'
          f'(错→对 {w} / 对→错 {l},净 {100 * (w - l) / n:+.1f})', flush=True)
