#!/usr/bin/env python3
"""e291 首轮答对的对话里、上一轮提交也对的错误追问轮:提交与 gold 在原库上的差别类型。
E = 原库结果相同(测试库才错);P = 列数不同(投影);S = 列数相同、行集合为 gold 的真子集 / 真超集(行范围);V = 两边都空 / 一边空;O = 行集合相同但顺序或重数不同;X = 其余。"""
import json, os, sqlite3, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e291_im_concentration'), os.path.join(REPO, 'src/experiments/e273_select_train')]
import conc as C


def run(sql, db):
    try:
        con = sqlite3.connect(f'file:{REPO}/data/sparc/database/{db}/{db}.sqlite?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='ignore')
        cur = con.execute(sql); r = cur.fetchall(); n = len(cur.description or []); con.close(); return r, n
    except Exception: return None, 0


def kind(sql, gold, db):
    a, na = run(sql, db); b, nb = run(gold, db)
    if a is None: return 'R 执行报错'
    if sorted(map(repr, a)) == sorted(map(repr, b or [])) and na == nb: return 'E 原库同结果' if a == b or 'order by' not in gold.lower() else 'O 顺序'
    if na != nb: return 'P 列数不同'
    if not a or not b: return 'V 一边为空'
    A, B = set(map(repr, a)), set(map(repr, b))
    if A == B: return 'O 重数 / 顺序'
    if A < B or A > B: return 'S 行范围'
    return 'X 其余'


def main():
    import sel as S
    T = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    sub = C.load(os.path.join(REPO, 'src/experiments/e286_em_select/pred_e286_em6.sql'))
    with ProcessPoolExecutor(16) as ex: ok = list(ex.map(C.ts, [(s, r['gold'], r['db_id']) for s, r in zip(sub, C.R)], chunksize=8))
    D = defaultdict(list)
    for q, r in enumerate(C.R): D[r['dialog_id']].append(q)
    c = Counter(); ex_ = defaultdict(list)
    for qs in D.values():
        if not ok[qs[0]]: continue
        for a, b in zip(qs, qs[1:]):
            if ok[b] or not ok[a]: continue
            t = T[b]; has = any(x['ok'] for x in t['cands']) or bool(t.get('route') and t['route']['ok'])
            k = kind(sub[b], C.R[b]['gold'], C.R[b]['db_id']); grp = '池有正解' if has else '池无正解'
            c[(grp, k)] += 1
            if len(ex_[(grp, k)]) < 2: ex_[(grp, k)].append((C.R[b]['question'], sub[b], C.R[b]['gold']))
    for k, v in sorted(c.items()): print(f'{k[0]} · {k[1]}:{v}')
    print()
    for k, L in sorted(ex_.items()):
        for q, s, g in L: print(f'[{k[0]}·{k[1]}] {q}\n   提交 {s[:150]}\n   gold {g[:150]}')


if __name__ == '__main__':
    main()
