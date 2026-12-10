#!/usr/bin/env python3
"""e281 补:(1) 集合运算按 首轮 / 追问 × 线索 分层,gold vs 候选比例,及"gold 集合运算轮"里池中有无集合运算正解;
(2) 排序方向改写 O1:问句有 order/sort 等排序词但无方向词、提交为 DESC ⇒ 改 ASC(复刻部署栈提交上测 train 测试库口径 / dev 官方的赢输)。"""
import json, os, re, sys
from collections import Counter, defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e281_conventions'), os.path.join(REPO, 'src/experiments/e278_train_testsuite'), os.path.join(REPO, 'src/experiments/e163_first_error')]
import sel as S
from j5 import setop, order_dir, DIRW, load
import tsjudge as TJ
from first_error import ts as offts
NEG = r"\b(not|never|n't|no|except|without)\b"; ALSO = r'\b(also|both|as well|too)\b'
for sp in ('train', 'dev'):
    T = load(sp); C = defaultdict(Counter)
    for t in T:
        q = ' ' + t['q'].lower() + ' '; gs = setop(t['gold'])
        for cue, rx in (('否定', NEG), ('also/both', ALSO)):
            if not re.search(rx, q): continue
            k = (('首轮' if t['tid'] == 0 else '追问'), cue)
            C[k]['n'] += 1; C[k]['gold'] += bool(gs); C[k]['cand'] += sum(bool(setop(c['sql'])) for c in t['cands'] if c['sql']) / 8
            if gs: C[k]['池有集合运算正解'] += any(c['ok'] and setop(c['sql']) for c in t['cands'])
    print(f'== {sp}')
    for k, v in sorted(C.items()): print(f'   {k[0]}·{k[1]:<10} n={v["n"]:>3} gold 集合运算 {100*v["gold"]/v["n"]:.1f}% | 候选 {100*v["cand"]/v["n"]:.1f}% | gold 集合运算轮中池有集合运算正解 {v["池有集合运算正解"]}/{v["gold"]}')
# (2) O1 改写
TJ.SUITE = os.path.join(REPO, 'src/experiments/e278_train_testsuite/suite_train')
for sp in ('train', 'dev'):
    T = load(sp); w = l = f = 0
    for t in T:
        ch = S.select(t); q = ' ' + t['q'].lower() + ' '
        if not ch['sql'] or order_dir(ch['sql']) != 'DESC' or re.search(DIRW, q) or not re.search(r'\b(order|sort|sorted|ordered|arrange)\b', q): continue
        new = re.sub(r'(?i)\s+DESC\b', ' ASC', ch['sql']); f += 1
        ok_new = TJ.judge((new, t['gold'], t['db']))[1][1] if sp == 'train' else bool(offts((new, t['gold'], t['db'])))
        w += ok_new and not ch['ok']; l += ch['ok'] and not ok_new
    print(f'O1(无方向词 DESC→ASC){sp}:开火 {f},赢 {w} / 输 {l}')
