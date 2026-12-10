#!/usr/bin/env python3
"""e292 J5:把 e289 的确定性执行核对用作选择层否决(可证伪约束,不改生成)。复刻栈选出的提交若触发核对项,
看 提交错的比例 vs 次优未触发簇(按票数)对的比例;两者之差 × 开火数 = 否决的净收益上界(train 自造测试库口径 / dev 官方)。
核对项:C 计数问句多行或非数值;O 单数问句多行;V 字符串字面值不在列中;J 连接表未被使用(Z 空结果与 E 报错已由回退 / 执行签名处理)。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e286_em_select')]
DBP = lambda db: os.path.join(REPO, 'data', 'sparc', 'database', db, db + '.sqlite')


def flags(a):
    from mtsql.gen.exec_check import report
    sql, q, db = a
    iss, _ = report(sql, q, DBP(db))
    f = set()
    for x in iss:
        if x.startswith('The question asks for a count'): f.add('C')
        elif x.startswith('The question asks for a single'): f.add('O')
        elif x.startswith('The value'): f.add('V')
        elif x.startswith('Table '): f.add('J')
    return a, ''.join(sorted(f))


def main():
    import em_class as EC
    for sp in ('train', 'dev'):
        S, T = EC.load(sp)
        rows = []
        for t in T:
            info = {}; ch = S.select(t, info=info)
            cands = [dict(c) for c in t['cands']]
            if t.get('route') and t['route']['sql']: cands[0] = dict(t['route'], slot=0)
            g = info.get('groups', {}); win = info.get('win')
            alts = sorted([k for k in g if k != win], key=lambda k: (-len(g[k]), min(cands[j]['slot'] for j in g[k])))
            rows.append((t, ch, [(cands[g[k][0]], len(g[k])) for k in alts], len(g[win]) if win is not None else 0))
        jobs = sorted({(r[1]['sql'], r[0]['q'], r[0]['db']) for r in rows if r[1]['sql']} | {(c['sql'], r[0]['q'], r[0]['db']) for r in rows for c, _ in r[2] if c['sql']})
        with ProcessPoolExecutor(20) as ex: F = dict(ex.map(flags, jobs, chunksize=8))
        c = Counter(); W = Counter()
        for t, ch, alts, nv in rows:
            f = F.get((ch['sql'], t['q'], t['db']), '')
            for k in set(f) | ({'任一'} if f else set()):
                c[(k, 'n')] += 1; c[(k, 'wrong')] += not ch['ok']
                alt = next(((a, v) for a, v in alts if not F.get((a['sql'], t['q'], t['db']), '')), None)
                if alt:
                    c[(k, 'alt')] += 1; c[(k, 'alt_ok')] += alt[0]['ok']; c[(k, 'gain')] += alt[0]['ok'] and not ch['ok']; c[(k, 'loss')] += ch['ok'] and not alt[0]['ok']
                    W[(k, nv, alt[1], alt[0]['ok'] and not ch['ok'], ch['ok'] and not alt[0]['ok'])] += 1
        print(f'== {sp}:{len(rows)} 轮')
        for k in ('C', 'O', 'V', 'J', '任一'):
            n = c[(k, 'n')]
            if not n: continue
            print(f'   {k}:提交开火 {n}({100*n/len(rows):.1f}%),提交错 {100*c[(k, "wrong")]/n:.1f}%;有未开火的次优簇 {c[(k, "alt")]},其对 {100*c[(k, "alt_ok")]/max(c[(k, "alt")], 1):.1f}%;'
                  f'全换 赢/输 {c[(k, "gain")]}/{c[(k, "loss")]}')
        for k in ('C', 'O', 'V', 'J'):
            byv = defaultdict(lambda: [0, 0])
            for (kk, nv, av, g, l), m in W.items():
                if kk == k: byv[(min(nv, 6), min(av, 3))][0] += g * m; byv[(min(nv, 6), min(av, 3))][1] += l * m
            if byv: print(f'   {k} 按(胜簇票, 次优票)赢/输:', {f'{a}v{b}': f'{x}/{y}' for (a, b), (x, y) in sorted(byv.items()) if x or y})


if __name__ == '__main__':
    main()
