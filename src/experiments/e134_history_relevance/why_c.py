#!/usr/bin/env python3
"""e134-3:C(链式改写+单轮示例)在深轮为何不如 B —— 比较两者的自足问句与 SQL。"""
import json, re
from collections import defaultdict, Counter
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
TR = {}
for run in ('e132b_chainrw_prevsql', 'e133c_chainrw_demos'):
    d = defaultdict(dict)
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); d[str(t['dialog_id'])][t['turn_id']] = t
    TR[run] = d
sc = lambda run, t: (re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$', TR[run][str(R[t]['dialog_id'])][R[t]['turn_id']]['response'] or '') or [None, ''])[1].strip() if True else ''
def get_sc(run, t):
    resp = TR[run][str(R[t]['dialog_id'])][R[t]['turn_id']]['response'] or ''
    m = re.search(r'(?im)^\s*SELF-CONTAINED\s*:\s*(.+)$', resp)
    return m.group(1).strip() if m else ''
B, C = 'e132b_chainrw_prevsql', 'e133c_chainrw_demos'
print('自足问句长度(字符)与"是否复制了上一轮自足问句的主体",按深度:')
print(f'{"":<6}{"B 改写长度":>12}{"C 改写长度":>12}{"B 与上轮改写重合度":>20}{"C 与上轮改写重合度":>20}')
for d in (1, 2, 3):
    idx = [t for t in range(N) if min(R[t]['turn_id'], 3) == d]
    def ov(run):
        vs = []
        for t in idx:
            cur, prev = get_sc(run, t), get_sc(run, t - 1)
            if not cur or not prev: continue
            a, b = set(cur.lower().split()), set(prev.lower().split())
            vs.append(len(a & b) / max(len(b), 1))
        return 100 * sum(vs) / max(len(vs), 1)
    lb = sum(len(get_sc(B, t)) for t in idx) / len(idx); lc = sum(len(get_sc(C, t)) for t in idx) / len(idx)
    print(f'{"轮"+str(d) if d<3 else "轮3+":<6}{lb:>12.0f}{lc:>12.0f}{ov(B):>19.1f}%{ov(C):>19.1f}%')
deep = [t for t in range(N) if R[t]['turn_id'] >= 2 and ts(B, t) and not ts(C, t)]
print(f'\n深轮(≥轮2)B 对 C 错:{len(deep)} 轮;反向 C 对 B 错:{sum(1 for t in range(N) if R[t]["turn_id"]>=2 and ts(C,t) and not ts(B,t))} 轮')
for t in deep[:6]:
    print(f'\n--- 轮{t} d{R[t]["dialog_id"]}-{R[t]["turn_id"]}  问句: {R[t]["question"]}')
    print(f'    上一轮 C 的自足问句: {get_sc(C, t-1)[:110]}')
    print(f'    B 改写: {get_sc(B, t)[:110]}')
    print(f'    C 改写: {get_sc(C, t)[:110]}')
    print(f'    B SQL : {(CH[B]["sql"].get(str(t)) or "")[:110]}')
    print(f'    C SQL : {(CH[C]["sql"].get(str(t)) or "")[:110]}')
    print(f'    gold  : {R[t]["gold"][:110]}')
