#!/usr/bin/env python3
"""e309 用户第 1 问:真正答错(TS 错)的提交里,连表(FROM 表集合)和 gold 不同的有多少;少连 / 多连;池里有没有表集合与 gold 相同且 TS 对的候选。
另列 只错一轮对话 中、池里没有 TS 正解的连表差异轮(供逐条读)。dev 官方测试库口径,提交 = e307b。"""
import os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e291_im_concentration')]
import sqlglot
from sqlglot import exp
import conc as C


def tabs(sql):
    try: return frozenset(t.name.lower() for t in sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite').find_all(exp.Table))
    except Exception: return None


def main():
    import sel as S
    T = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    sub = C.load(os.path.join(REPO, 'src/experiments/e305_im_em/pred_e307b_em.sql'))
    with ProcessPoolExecutor(8) as ex: ok = list(ex.map(C.ts, [(s, r['gold'], r['db_id']) for s, r in zip(sub, C.R)], chunksize=8))
    D = defaultdict(list)
    for q, r in enumerate(C.R): D[r['dialog_id']].append(q)
    single = {q for qs in D.values() for q in qs if sum(not ok[x] for x in qs) == 1 and not ok[q]}
    c = Counter(); show = []
    for q, r in enumerate(C.R):
        if ok[q]: continue
        a, g = tabs(sub[q]), tabs(r['gold'])
        if a is None or g is None: c['解析失败'] += 1; continue
        if a == g: c['表集合相同(错在别处)'] += 1; continue
        kind = '少连(gold 有我们没有)' if a < g else ('多连(我们有 gold 没有)' if a > g else '换了表')
        c[kind] += 1
        has = any(x['ok'] for x in T[q]['cands'])
        c[(kind, '池有 TS 正解' if has else '池无 TS 正解')] += 1
        if q in single and not has: show.append((kind, r, sub[q]))
    print(f'TS 错的提交 {sum(not x for x in ok)} 轮:')
    for k in ('表集合相同(错在别处)', '少连(gold 有我们没有)', '多连(我们有 gold 没有)', '换了表', '解析失败'):
        if c[k]: print(f'   {k}:{c[k]}' + (f'(池有 TS 正解 {c[(k, "池有 TS 正解")]} / 池无 {c[(k, "池无 TS 正解")]})' if (k, '池有 TS 正解') in c or (k, '池无 TS 正解') in c else ''))
    print(f'\n只错一轮对话中、池无 TS 正解的连表差异轮 {len(show)}:')
    for kind, r, s in show:
        print(f'[{kind}][{r["db_id"]} 轮{r["turn_id"]}] {r["question"]}\n   我们 {s[:160]}\n   gold {r["gold"][:160]}')


def missing_with_answer():
    """少连且池里有 TS 正解的轮:我们的提交 / 池中 TS 正确且表集合含 gold 表的候选 / gold。"""
    import sel as S
    T = S.prepare('dev', 'src/runs/e140_route_det/traces.jsonl')
    sub = C.load(os.path.join(REPO, 'src/experiments/e305_im_em/pred_e307b_em.sql'))
    with ProcessPoolExecutor(8) as ex: ok = list(ex.map(C.ts, [(s, r['gold'], r['db_id']) for s, r in zip(sub, C.R)], chunksize=8))
    for q, r in enumerate(C.R):
        if ok[q]: continue
        a, g = tabs(sub[q]), tabs(r['gold'])
        if a is None or g is None or not a < g: continue
        good = [x for x in T[q]['cands'] if x['ok']]
        if not good: continue
        info = {}; S.select(T[q], info=info); gr = info.get('groups', {}); w = info.get('win')
        print(f'[{r["db_id"]} 轮{r["turn_id"]}] {r["question"]}  (胜出簇 {len(gr.get(w, []))} 票;正确候选 {len(good)} 条)\n   我们 {sub[q][:150]}\n   池对 {good[0]["sql"][:150]}\n   gold {r["gold"][:150]}')


if __name__ == '__main__':
    missing_with_answer() if len(sys.argv) > 1 and sys.argv[1] == 'missing' else main()
