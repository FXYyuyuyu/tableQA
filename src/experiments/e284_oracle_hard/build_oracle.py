#!/usr/bin/env python3
"""e284 用户问题 2 的上界实验:train 镜像集"池全错"(自造测试库口径)的轮,按 gold 选 2 个结构对口的 train 示例
(同难点结构 {集合运算 / 嵌套 / 分组};追问轮再要求"上一轮→本轮"改动成分相同;不足时放宽为只要求结构;按问句词面相似排序;排除同库)。
A = 示例附本链六行程式(以 gold 为目标反推,e246 / e260 已有);B = 同样示例不附程式。输出 oracle_A.json / oracle_B.json / targets.json。"""
import json, os, re, sys
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e273_select_train'), os.path.join(REPO, 'src/experiments/e248_ops_check')]
sys.argv = sys.argv[:1] + ['train']
import sel as S
import opdiff as O
import mtsql.planning.transition as TR
import sqlglot
from sqlglot import exp
E = os.path.join(REPO, 'src/experiments/e284_oracle_hard')


def feat(g):
    try: a = sqlglot.parse_one((g or '').replace('"', "'"), read='sqlite')
    except Exception: return frozenset()
    f = set()
    if a.find(exp.Intersect) or a.find(exp.Except) or a.find(exp.Union): f.add('set')
    if len(list(a.find_all(exp.Select))) > 1: f.add('nest')
    if a.find(exp.Group): f.add('group')
    return frozenset(f)


def comps(a, b):
    L = O.diff(O.comp(a), O.comp(b)) or set()
    return frozenset({x.rstrip('+-~') for x in L} - {'SAME'})


toks = lambda s: set(re.findall(r'[a-z0-9]+', (s or '').lower()))
T = S.prepare('train'); TS = json.load(open(os.path.join(REPO, 'src/experiments/e278_train_testsuite/ts_labels_train.json')))
okc = lambda c, t: bool(c['sql']) and bool(TS.get('\x1f'.join((c['sql'], t['gold'], t['db'])), 0))
idx = {(t['did'], t['tid']): t for t in T}
targets = [t for t in T if not any(okc(c, t) for c in t['cands'])]
I = TR.TransitionIndex('sparc'); bdb, fdb = I._db_lists()
trans = [(e, bdb[op][j]) for op, L in I.buckets.items() for j, e in enumerate(L)]
first = list(zip(I.first_turns(), fdb))
PF = {x['key']: x for x in map(json.loads, open(os.path.join(REPO, 'src/experiments/e260_first_prog/first_programs_Qwen3-8B.jsonl'))) if x.get('ok')}
PT = {x['key']: x for x in map(json.loads, open(os.path.join(REPO, 'src/experiments/e246_program_demos/programs.jsonl'))) if x.get('ok')}
nf = lambda s: ' '.join((s or '').lower().split()).rstrip(';').strip(); nk = lambda s: ' '.join((s or '').lower().split())
FT = {id(e): feat(e['cur_sql']) for e, _ in first}; FTR = {id(e): (feat(e['cur_sql']), comps(e['prev_sql'], e['cur_sql'])) for e, _ in trans}
A, B, stat = {}, {}, Counter()
for t in targets:
    key = f'{t["did"]}|{t["tid"]}'; gf = feat(t['gold'])
    if t['tid'] == 0:
        pool = [e for e, db in first if db != t['db']]
        full = [e for e in pool if FT[id(e)] == gf]; q = toks(t['q'])
        rank = lambda L: sorted(L, key=lambda e: -len(q & toks(e['cur_q'])))
        pick = rank(full)[:2]; stat['首轮'] += 1
        prog = lambda e: PF.get(nf(e['cur_q']) + ' || ' + nf(e['cur_sql']))
    else:
        p = idx[(t['did'], t['tid'] - 1)]; gc = comps(p['gold'], t['gold'])
        pool = [e for e, db in trans if db != t['db']]
        full = [e for e in pool if FTR[id(e)] == (gf, gc)]; q = toks(t['q']) | toks(p['q'])
        rank = lambda L: sorted(L, key=lambda e: -len(q & (toks(e['cur_q']) | toks(e['prev_q']))))
        pick = rank(full)[:2]
        if len(pick) < 2: pick += [e for e in rank([e for e in pool if FTR[id(e)][0] == gf]) if e not in pick][:2 - len(pick)]; stat['追问·放宽'] += 1
        stat['追问'] += 1
        prog = lambda e: PT.get(nk(e['prev_q']) + ' || ' + nk(e['cur_q']) + ' || ' + nk(e['cur_sql']))
    if not pick: stat['无示例'] += 1; continue
    B[key] = [dict(e) for e in pick]
    A[key] = [dict(e, _prog=prog(e)) if prog(e) else dict(e) for e in pick]
    stat['附上程式的示例'] += sum(bool(prog(e)) for e in pick); stat['示例'] += len(pick)
json.dump(A, open(f'{E}/oracle_A.json', 'w'), ensure_ascii=False); json.dump(B, open(f'{E}/oracle_B.json', 'w'), ensure_ascii=False)
json.dump(sorted(A), open(f'{E}/targets.json', 'w'))
print(f'目标轮(池全错,测试库口径){len(targets)};' + ', '.join(f'{k} {v}' for k, v in stat.items()))
