#!/usr/bin/env python3
"""e340(零 GPU):修正旧后处理 _normalize_and_truncate 的三处语义改动,看 7 链池的变化。静态复刻:只改投票用的候选,不改链自身历史。
变体:A 只保留带 IS NULL 的 LEFT JOIN(反连接);L 保留全部 LEFT JOIN;B 被截断的 SQL 恢复原文(能修则修,不能执行就不投票);C 保留 SELECT T.*。
用法:fix_eval.py <sparc|cosql> <train|dev> <变体,...> 例 A,L,B,C,AB,ABC"""
import json, re, sys, os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
ds, sp = sys.argv[1], sys.argv[2]; VS = sys.argv[3].split(',')
sys.argv = ['x', ds, sp]
src = open('src/experiments/e339_diverse_prompts/div_eval.py').read().split('for nm in names:')[0].replace("ds, sp = sys.argv[1], sys.argv[2]; names = sys.argv[3:]\nsys.argv = ['x', ds, sp]\n", "names = []\n")
exec(src, globals())
from mtsql.gen.parser import extract_sql_block
R = {('sparc', 'train'): 'e216_e055fp_firstA e318t_plan1 e147_edit e170_shapefirst_vhfollow e147_e005 e318t_a7ng e147_chainrw_v2',
     ('cosql', 'train'): 'e326t_e055fp_lesson e326t_plan1 e326t_edit e326t_e170fix e326t_e005 e326t_a7ng e326t_chainrw',
     ('sparc', 'dev'): 'e316r_e215d_e055fp_lessonfirst e318d_plan1 e316r_e139_edit e316r_e224d_e170_fix e316r_e139_e005 e313d_p5 e316r_e142_chainrw_bankv2',
     ('cosql', 'dev'): 'e316c_e055fp_lesson e318c_plan1 e316c_edit e316c_e170fix e316c_e005 e318c_a7ng e316c_chainrw'}[(ds, sp)].split()


def raw_sql(resp):
    r = re.sub(r'(?is)<think>.*?</think>', '', resp or ''); r = re.sub(r'(?is)^.*</think>', '', r)
    return extract_sql_block(r)


def norm0(s, keep_left=False):
    s = ' '.join(s.replace('==', '=').replace('<>', '!=').strip(';').split()).replace('INNER JOIN', 'JOIN').replace('inner join', 'join')
    return s if keep_left else s.replace('LEFT JOIN', 'JOIN').replace('left join', 'join')


TR = []
for r in R:
    d = {}
    for l in open(f'src/runs/{r}/traces.jsonl'):
        x = json.loads(l); d[(str(x['dialog_id']), str(x['turn_id']))] = raw_sql(x.get('response'))
    TR.append(d)
LEFT = re.compile(r'(?i)\bleft\s+(outer\s+)?join\b'); NUL = re.compile(r'(?i)\bis\s+null\b')


def left_patch(m, p, anti):
    if not LEFT.search(m) or (anti and not NUL.search(m)): return p
    seq = re.findall(r'(?i)\b(left\s+(?:outer\s+)?join|inner\s+join|cross\s+join|join)\b', m); pj = list(re.finditer(r'(?i)\bjoin\b', p))
    if len(seq) != len(pj): return p
    for s, j in reversed(list(zip(seq, pj))):
        if s.lower().startswith('left'): p = p[:j.start()] + 'LEFT ' + p[j.start():]
    return p


def truncated(m, p):
    n = norm0(m); a, b = p.split(), n.split()
    return bool(p) and len(a) < len(b) and b[:len(a) - 1] == a[:-1]


def patch(v, m, p):
    if not m: return p
    if 'B' in v and truncated(m, p):
        return norm0(m, keep_left='A' in v or 'L' in v)
    if 'A' in v: p = left_patch(m, p, True)
    if 'L' in v: p = left_patch(m, p, False)
    if 'C' in v:
        x = re.match(r'(?is)\s*SELECT\s+(DISTINCT\s+)?(\w+\.\*)', m); y = re.match(r'(?is)\s*SELECT\s+(DISTINCT\s+)?\*', p)
        if x and y: p = p[:y.start()] + 'SELECT ' + (x.group(1) or '') + x.group(2) + p[y.end():]
    return p


if sp == 'train':
    import slot_swap as SS
    _prep = S._prep_one

    def lab(items):
        TS = json.load(open(SS.LAB[ds])); miss = sorted(a for a in items if a[0] and '\x1f'.join(a) not in TS)
        if miss:
            with ProcessPoolExecutor(8) as ex: TS.update({'\x1f'.join(a): int(v[1]) for a, v in ex.map(SS.TJ.judge, miss, chunksize=8)})
            json.dump(TS, open(SS.LAB[ds], 'w'))
        return {a: bool(TS.get('\x1f'.join(a), 0)) for a in items}
else:
    def _prep(a): return a, prep(*a)
    lab = lambda items: labels(f'{DSN} dev', items)

for v in VS:
    T = []; jobs = set(); new = {}
    for i, t in enumerate(BASE):
        key = (str(t['did']), str(t['tid']))
        for k, c in enumerate(t['cands']):
            p = patch(v, TR[k].get(key, ''), c['raw'])
            if p != c['raw']: new[(i, k)] = p; jobs.add((p, t['db']))
    with ProcessPoolExecutor(8) as ex: P = dict(ex.map(_prep, sorted(jobs), chunksize=8))
    items = {(P[(p, BASE[i]['db'])][0], BASE[i]['gold'], BASE[i]['db']) for (i, k), p in new.items()}
    L = lab(items)
    ch = Counter(); flip = Counter(); ex_ = []
    for i, t in enumerate(BASE):
        cs = list(t['cands'])
        for k in range(len(cs)):
            if (i, k) in new:
                s, r4 = P[(new[(i, k)], t['db'])]; ok = bool(s) and L.get((s, t['gold'], t['db']), False)
                ch['改动'] += 1; ch['错→对'] += ok and not cs[k]['ok']; ch['对→错'] += cs[k]['ok'] and not ok
                cs[k] = dict(cs[k], raw=new[(i, k)], sql=s, r4=r4, ok=ok)
        T.append(dict(t, cands=cs))
    print(f'  变体 {v}:候选 {dict(ch)};池 {delta(S.set_ctx(T))}', flush=True)
