#!/usr/bin/env python3
"""e259 用户第 2 点:先按"取哪些行"投票确定主体,再在主体内决定投影。
投影兼容:两候选执行结果行数相同,且列少的一方每一列都能在另一方找到取值多重集相同的列(一一对应)⇒ 同一批行、不同投影
(如 SELECT name ⊂ SELECT name, id ⊂ SELECT *;GROUP BY 带键 / 不带键)。按兼容关系连通成"主体组",
主体票 = 组内候选数;胜出主体内按完整结果签名多数(平票取槽位靠前)定投影。对照:原执行签名多数票。
报 首轮 / 追问 / 全部 的 赢/输 与正确率;另报"主体胜出组 ≠ 原胜出组"的轮数。用法:body_vote.py train|dev [首轮|全部]"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
from mtsql.common import bootstrap_paths, db_path; bootstrap_paths()
from mtsql.execution import executor
import sync_run as SR

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
SCOPE = sys.argv[2] if len(sys.argv) > 2 else '全部'
CH = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
      'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SPLIT]
TAG = {'train': 'e247t5', 'dev': 'e241'}[SPLIT]


def cols(a):
    sql, db = a
    r = executor.run(sql or '', db_path('sparc', db))
    if r.status != 'ok' or not r.rows: return None
    if len(r.rows) > 5000: return None
    cs = list(zip(*r.rows))
    return len(r.rows), tuple(sorted(tuple(sorted(map(repr, c))) for c in cs))


def compat(a, b):
    """a, b = (行数, 各列取值多重集);列少者每列都能在另一方匹配到(多重集匹配,一一对应)。"""
    if a is None or b is None or a[0] != b[0]: return False
    x, y = (a[1], b[1]) if len(a[1]) <= len(b[1]) else (b[1], a[1])
    pool = Counter(y)
    for c in x:
        if pool[c] <= 0: return False
        pool[c] -= 1
    return True


def main():
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{TAG}_{r}/traces.jsonl'))} for r in CH]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1])); n = len(keys)
    OK = json.load(open(f'src/experiments/e258_turn_depth/ok_{TAG}.json')); ok = {(c, k): bool(OK[c * n + q]) for c in range(8) for q, k in enumerate(keys)}
    if SCOPE == '首轮': keys = [k for k in keys if k[1] == 0]
    jobs = [(T[c][k]['pred_sql'] or '', T[c][k]['db_id']) for c in range(8) for k in keys]
    with ProcessPoolExecutor(16) as ex: CO = list(ex.map(cols, jobs, chunksize=16))
    m = len(keys); C = {(c, k): CO[c * m + q] for c in range(8) for q, k in enumerate(keys)}
    st = Counter()
    for k in keys:
        S = [SR.sig(T[c][k]['pred_sql'] or '', T[c][k]['db_id'], 'sparc') for c in range(8)]
        grp = defaultdict(list)
        for c in range(8):
            if S[c] is not None: grp[S[c]].append(c)
        if not grp: continue
        w0 = max(grp, key=lambda s: (len(grp[s]), -min(grp[s]))); v0 = min(grp[w0])
        # 主体组:候选按投影兼容连通
        par = list(range(8))
        def f(x):
            while par[x] != x: par[x] = par[par[x]]; x = par[x]
            return x
        for a in range(8):
            for b in range(a + 1, 8):
                if S[a] is not None and S[b] is not None and (S[a] == S[b] or compat(C[(a, k)], C[(b, k)])): par[f(a)] = f(b)
        body = defaultdict(list)
        for c in range(8):
            if S[c] is not None: body[f(c)].append(c)
        wb = max(body, key=lambda r: (len(body[r]), -min(body[r])))
        mem = body[wb]; sub = defaultdict(list)
        for c in mem: sub[S[c]].append(c)
        w1 = max(sub, key=lambda s: (len(sub[s]), -min(sub[s]))); v1 = min(sub[w1])
        part = '首轮' if k[1] == 0 else '追问'
        st[part, 'n'] += 1; st[part, '原'] += ok[(v0, k)]; st[part, '新'] += ok[(v1, k)]
        st[part, '赢'] += ok[(v1, k)] and not ok[(v0, k)]; st[part, '输'] += ok[(v0, k)] and not ok[(v1, k)]
        st[part, '改选'] += S[v1] != S[v0]; st[part, '主体合并'] += len(body[wb]) > len(grp[S[v1]])
    for part in ('首轮', '追问'):
        nn = st[part, 'n']
        if not nn: continue
        print(f'== {SPLIT} {part} {nn} 轮:原数票 {100*st[part, "原"]/nn:.2f} → 主体先行 {100*st[part, "新"]/nn:.2f}  赢/输 {st[part, "赢"]}/{st[part, "输"]}'
              f'  改选 {st[part, "改选"]} 轮;胜出主体含多种投影的轮 {st[part, "主体合并"]}')


if __name__ == '__main__':
    main()
