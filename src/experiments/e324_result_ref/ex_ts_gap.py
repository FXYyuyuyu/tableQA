#!/usr/bin/env python3
"""e324 步骤 2(零 GPU):"原库对、扰动库错"(EX 对 TS 错)的轮。CoSQL 我们 QM-EX−QM-TS 7.35 vs Rose 5.86、IM 11.2 vs 9.55 ⇒ 差距一部分在稳健性。
复刻栈胜者：原库签名 = gold 签名 但 TS 错;其中 同簇内有 TS 对的候选(换代表可救)/ 无(需另一种写法)。全对上限 = 把这些轮改对后的 QM/IM。
另按胜者形态粗分原因：硬编码字面值(不在当前问句)/ LIMIT 取并列 / 无 DISTINCT 去重 / LIKE vs = / 其他。"""
import json, os, sys, re
import numpy as np
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e316_paper_runs']; sys.path.insert(0, 'src/experiments/e324_result_ref')
import sel as S, p0_core as P
from refval import intext
LIT = re.compile(r"'([^']*)'|\"([^\"]*)\"|(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")


def why(s, g, q):
    sl, gl, ql = s.lower(), g.lower(), q.lower()
    L = {(a or b or c).lower() for a, b, c in LIT.findall(s)} - {'1', '0', ''}
    if any(v not in ql and v not in gl for v in L): return '硬编码字面值'
    if 'limit' in sl and 'limit' not in gl: return 'LIMIT 取并列'
    if ('distinct' in gl) != ('distinct' in sl): return 'DISTINCT 差异'
    if (' like ' in gl) != (' like ' in sl): return 'LIKE vs ='
    if (' join ' in sl) != (' join ' in gl) or (' in (' in sl.replace('in(', 'in (')) != (' in (' in gl.replace('in(', 'in (')): return 'JOIN/IN 去重'
    return '其他'


def _main():
  for name, ds in (('cache_dev_e313b', 'SParC'), ('cache_dev_e316cfz', 'CoSQL')):
    T = json.load(open(f'src/experiments/e273_select_train/{name}.json'))
    W = [S.select(t, prune=False, use_route=False) for t in T]; q = np.array([bool(w['ok']) for w in W])
    c = Counter(); fix = q.copy(); fix2 = q.copy()
    for i, t in enumerate(T):
        if q[i]: continue
        gs = (S.exq(t['gold'], t['db']) or {}).get('sig'); ws = (S.exq(W[i]['sql'], t['db']) or {}).get('sig')
        if gs is None or ws != gs: continue
        k = '首轮' if t['tid'] == 0 else '追问'; c[k] += 1
        same = [x for x in t['cands'] if (S.exq(x['sql'], t['db']) or {}).get('sig') == ws]
        rescue = any(x['ok'] for x in same); c[k + '·簇内有 TS 对'] += rescue; fix[i] = fix[i] or rescue; fix2[i] = True
        c['原因:' + why(W[i]['sql'], t['gold'], t['q'])] += 1
    mb = P.metr(T, q); m1 = P.metr(T, fix); m2 = P.metr(T, fix2)
    print(f'== {ds}:{P.fmt(mb)}\n   EX 对 TS 错: ' + ' '.join(f'{k} {v}' for k, v in c.items()))
    print(f'   换簇内代表上限 QM {m1["QM"]-mb["QM"]:+.2f} IM {m1["IM"]-mb["IM"]:+.2f} | 全部改对上限 QM {m2["QM"]-mb["QM"]:+.2f} IM {m2["IM"]-mb["IM"]:+.2f}')


if __name__ == '__main__':
    _main()
