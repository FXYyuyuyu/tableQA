#!/usr/bin/env python3
"""e324 步骤 0(零 GPU):检验"结果指称 + 关系式改写链"的前提与可达头寸。
对冻结池(SParC e313b / CoSQL e316cfz)追问轮:
 (1) 胜者 vs gold 的子句级错误:投影(SELECT) / 集合(FROM·WHERE·GROUP·HAVING) / 排序(ORDER·LIMIT) / 复合(集合运算);
 (2) gold 与上一轮 gold 的关系:同集合换投影 / 细化(上一轮 WHERE ⊂ 当前) / 其他;
 (3) 票型:正解簇票数、8 链全同错;单链替换一票能翻盘的轮数;
 (4) 只错 1 轮的失败段(IM 可收割面)按 (1)(2) 分布。"""
import json, os, sys, re, itertools
import numpy as np
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e316_paper_runs']
import sel as S, p0_core as P
import sqlglot
from sqlglot import exp

N = lambda e: re.sub(r'\s+', ' ', re.sub(r'\b\w+\.', '', e.sql(dialect='sqlite').lower())).strip()


def parts(sql):
    try: a = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    if not isinstance(a, exp.Select): return {'compound': N(a)}
    w = a.args.get('where'); conj = set()
    if w is not None:
        st = [w.this]
        while st:
            x = st.pop()
            if isinstance(x, exp.And): st += [x.left, x.right]
            elif isinstance(x, exp.Paren) and isinstance(x.this, exp.And): st.append(x.this)
            else: conj.add(N(x))
    return {'sel': frozenset(N(e) for e in a.expressions),
            'from': frozenset(t.name.lower() for t in a.find_all(exp.Table)),
            'where': frozenset(conj),
            'grp': N(a.args['group']) if a.args.get('group') else '', 'hav': N(a.args['having']) if a.args.get('having') else '',
            'ord': (N(a.args['order']) if a.args.get('order') else '') + '|' + (N(a.args['limit']) if a.args.get('limit') else '')}


def err_kind(p, g):
    if p is None or g is None: return '解析失败'
    if 'compound' in p or 'compound' in g: return '复合'
    ks = []
    if p['sel'] != g['sel']: ks.append('投影')
    if (p['from'], p['where'], p['grp'], p['hav']) != (g['from'], g['where'], g['grp'], g['hav']): ks.append('集合')
    if p['ord'] != g['ord']: ks.append('排序')
    return '+'.join(ks) or '同形(值/别名)'


def rel(g, gp):
    if g is None or gp is None or 'compound' in g or 'compound' in gp: return '其他'
    same = (g['from'], g['where'], g['grp'], g['hav']) == (gp['from'], gp['where'], gp['grp'], gp['hav'])
    if same: return '同集合'
    if gp['where'] and gp['where'] < g['where']: return '细化'
    return '其他'


if __name__ == '__main__':
 for name, ds in (('cache_dev_e313b', 'SParC'), ('cache_dev_e316cfz', 'CoSQL')):
     T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
     W = [S.select(t, prune=False, use_route=False) for t in T]; q = np.array([bool(w['ok']) for w in W])
     key = {(t['did'], t['tid']): i for i, t in enumerate(T)}
     D = P.dlgs(T); one = set()
     for v in D:
         bad = [i for i in v if not q[i]]
         if len(bad) == 1: one.add(bad[0])
     c = Counter(); cr = Counter(); n = 0; nf = 0; vote = Counter(); one_c = Counter(); swing = 0; swing1 = 0
     for i, t in enumerate(T):
         if t['tid'] == 0: continue
         nf += 1; pi = key[(t['did'], t['tid'] - 1)]
         g, gp = parts(t['gold']), parts(T[pi]['gold']); r = rel(g, gp); cr[r] += 1; cr[r + '·错'] += not q[i]
         if q[i]: continue
         n += 1; k = err_kind(parts(W[i]['sql']), g); prev_ok = bool(q[pi])
         c[k] += 1; c[(k, r)] += 1; c['上一轮对'] += prev_ok; c[(k, '上一轮对')] += prev_ok
         sig = [(S.exq(x['sql'], t['db']) or {}).get('sig') for x in t['cands']]
         okc = [x['ok'] for x in t['cands']]; cnt = Counter(s for s in sig if s is not None)
         top = max(cnt.values()) if cnt else 0; okv = max([cnt[s] for s, o in zip(sig, okc) if o and s is not None] or [0])
         tag = '8 链全同错' if len(set(sig)) == 1 else ('池无正解' if not any(okc) else f'正解簇 {okv} 票 / 胜簇 {top} 票')
         vote['8 链全同错' if len(set(sig)) == 1 else ('池无正解' if not any(okc) else ('正解差 1 票内' if okv >= top - 1 else '正解差 ≥2 票'))] += 1
         # 换一条非正解链为正解：正解簇 +1、胜簇可能 -1 → 差 ≤2 时可能翻盘(上限)
         if any(okc) and okv + 1 >= top - 1 + (0 if okv + 1 > top - 1 else 0): swing += okv + 1 > top - 1 or (okv + 1 == top - 1 and False)
         if i in one: one_c[k] += 1; one_c[(k, r)] += 1; one_c['票:' + vote_last] if False else None
         if i in one: one_c['票:' + ('8 链全同错' if len(set(sig)) == 1 else ('池无正解' if not any(okc) else ('差≤1' if okv >= top - 1 else '差≥2')))] += 1
     print(f'\n=== {ds}:追问 {nf} 轮，投票错 {n};上一轮投票对 {c["上一轮对"]}')
     print('  gold 与上一轮 gold 关系(全部追问 / 其中错):', ' '.join(f'{r} {cr[r]}/{cr[r+"·错"]}' for r in ('同集合', '细化', '其他')))
     for k, v in c.most_common():
         if isinstance(k, str) and k != '上一轮对':
             print(f'  {k}: {v} ({100*v/n:.1f}%) 上一轮对 {c[(k,"上一轮对")]} | 关系 ' + ' '.join(f'{r} {c[(k, r)]}' for r in ('同集合', '细化', '其他')))
     print('  票型:', dict(vote), '| 单链翻盘上限(正解差 ≤1 票)', vote['正解差 1 票内'])
     m1 = sum(v for k, v in one_c.items() if isinstance(k, str) and not k.startswith('票:'))
     print(f'  只错 1 轮且错在追问的失败段 {m1}(每段 = IM {100/len(D):.2f}pp):', {k: v for k, v in one_c.items() if isinstance(k, str)})
