#!/usr/bin/env python3
"""e328 步骤 1:CoSQL train 镜像(复刻栈 + U/IX/NOJ2,TS 口径)只错一轮的段，导出错轮供人工判读:
前文问句与 gold、本轮问句、gold、各执行簇(票数 / 槽 / 代表 SQL / TS 对否 / 结果前几行)。
用法:dump.py <has|none> → has_right.txt / no_right.txt"""
import os, sys, json, random
from collections import defaultdict
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
os.environ.update(UNCAST='1', UGROUND='1', IXPREF='1', NOJ2='1')
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e278_train_testsuite', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from slot_swap import BASE, labeled
import sqlite3


def rows(sql, db, n=4):
    try:
        con = sqlite3.connect(f'file:data/cosql/database/{db}/{db}.sqlite?mode=ro', uri=True); con.text_factory = lambda b: b.decode(errors='replace')
        cur = con.execute(sql); r = cur.fetchmany(200); return f'{len(r)}{"+" if len(r) == 200 else ""} 行 ' + str(r[:n])[:300]
    except Exception as e: return 'ERR ' + str(e)[:80]


if __name__ == '__main__':
    mode = sys.argv[1]
    runs0, tag0 = BASE['cosql']; A = labeled('cosql', runs0, tag0)
    W = [S.select(t, prune=False, use_route=False) for t in A]
    by = defaultdict(list)
    for i, t in enumerate(A): by[t['did']].append(i)
    out = []; k = 0
    for d, ix in sorted(by.items(), key=lambda x: int(x[0])):
        ix.sort(key=lambda i: A[i]['tid']); bad = [i for i in ix if not W[i]['ok']]
        if len(bad) != 1: continue
        i = bad[0]; t = A[i]; has = any(c['ok'] for c in t['cands'])
        if (mode == 'has') != has: continue
        k += 1
        cl = defaultdict(list)
        for c in t['cands']: cl[(S.exq(c['sql'], t['db']) or {}).get('sig') if c['sql'] else None].append(c)
        ws = (S.exq(W[i]['sql'], t['db']) or {}).get('sig')
        s = [f'##### [{k}] did={d} 轮 {ix.index(i) + 1}/{len(ix)} db={t["db"]}']
        for j in ix[:ix.index(i)]: s.append(f'  前 Q: {A[j]["q"]}\n     G: {A[j]["gold"]}')
        s.append(f'  本 Q: {t["q"]}\n  GOLD: {t["gold"]}\n        → {rows(t["gold"], t["db"])}')
        for sg, cs in sorted(cl.items(), key=lambda x: -len(x[1])):
            rep = W[i] if sg == ws else cs[0]
            s.append(f'  {"★胜" if sg == ws else "  簇"} {len(cs)} 票 槽{[c["slot"] for c in cs]} TS对{[int(c["ok"]) for c in cs]}: {rep["sql"]}\n        → {rows(rep["sql"], t["db"])}')
            for c in cs:
                if c['ok'] != rep['ok'] and c['sql'] != rep['sql']: s.append(f'        (簇内 TS 对成员 槽{c["slot"]}: {c["sql"]})')
        out.append('\n'.join(s))
    open(f'src/experiments/e328_im_audit/{"has_right" if mode == "has" else "no_right"}.txt', 'w').write('\n\n'.join(out))
    print(mode, k)
