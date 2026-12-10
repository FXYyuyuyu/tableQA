#!/usr/bin/env python3
"""e163-E:dev 现役部署(72.73)全部错轮的可修复性总表(零 GPU)。
错轮 = 部署提交 TS 错。分两层:
  池内有正解(8 链中至少一条 TS 对)→ 选择端可修复;按"答对链数 vs 胜出簇票数"分票差。
  池内无正解 → 用人工审读标签(首错 114 轮 labels_noans114_v2.json + 首错之后 76 轮 labels_noans_later.json)。
对话级:失败对话按"其错轮里是否含 G / 是否全部选择端可修复"分组,回答"修完可修复轮后 IM 能回来多少段"。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
import anatomy as A
from transform_probe import canon, run
from first_error import ts

keys, META, SQL, TSL = A.load('dev')
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
by = defaultdict(dict)
for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
lines = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e160_A.sql', encoding='utf-8')]
it = iter(lines); pred = {}
for i in range(max(by) + 1):
    if i > 0: next(it)
    for j in sorted(by.get(i, {})): pred[(str(i), j)] = next(it)
with ProcessPoolExecutor(max_workers=16) as ex:
    DEP = dict(zip(keys, ex.map(ts, [(pred[k], META[k]['gold'], META[k]['db']) for k in keys], chunksize=8)))
jobs = sorted({(SQL[(n, k)], META[k]['db']) for n in A.NM for k in keys})
with ProcessPoolExecutor(max_workers=20) as ex: CAN = {a: canon(r) for a, r in ex.map(run, jobs, chunksize=64)}

LAB = {}
for fn, txt in (('labels_noans114_v2.json', 'noans114.txt'), ('labels_noans_later.json', 'noans_later.txt')):
    idx = {}
    for l in open(f'src/experiments/e163_first_error/{txt}', encoding='utf-8'):
        m = re.match(r"##### \[(\d+)\] \('(\d+)', (\d+)\)", l)
        if m: idx[m[1]] = (m[2], int(m[3]))
    for i, v in json.load(open(f'src/experiments/e163_first_error/{fn}', encoding='utf-8')).items():
        LAB[idx[i]] = v

N = len(keys); wrong = [k for k in keys if not DEP[k]]
has = [k for k in wrong if any(TSL[(n, k)] for n in A.NM)]; no = [k for k in wrong if k not in has]
assert set(no) == set(LAB), (len(no), len(LAB), len(set(no) - set(LAB)), len(set(LAB) - set(no)))
pp = lambda x: f'{x:>4} 轮 {100*x/N:5.2f}pp'
print(f'dev {N} 轮,部署 TS {100*(N-len(wrong))/N:.2f};错 {len(wrong)} 轮')
# 选择端可修复:票差
def gap(k):
    g = Counter(CAN.get((SQL[(n, k)], META[k]['db'])) for n in A.NM if CAN.get((SQL[(n, k)], META[k]['db'])) is not None)
    win = g.most_common(1)[0][1] if g else 0
    right = max((len(ns) for c, ns in _groups(k).items() if any(TSL[(n, k)] for n in ns)), default=0)
    return win - right
def _groups(k):
    g = defaultdict(list)
    for n in A.NM: g[CAN.get((SQL[(n, k)], META[k]['db']))].append(n)
    return g
gb = Counter()
for k in has:
    d = gap(k); gb['平票(簇内代表挑错或平票输)' if d <= 0 else ('票差1' if d == 1 else ('票差2-3' if d <= 3 else '票差≥4'))] += 1
print(f'\n[1] 池内有正解(选择端可修复){pp(len(has))}')
for b in ('平票(簇内代表挑错或平票输)', '票差1', '票差2-3', '票差≥4'): print(f'      {b:<22}{pp(gb[b])}')
C = Counter(LAB[k]['cls'] for k in no)
cas = Counter((LAB[k]['cls'], LAB[k].get('cascade', '')) for k in no)
bl = sum(LAB[k]['cls'] == 'G' and LAB[k].get('borderline') for k in no)
print(f'\n[2] 池内无正解{pp(len(no))}(人工审读全覆盖:首错 114 + 首错之后 76)')
name = {'M': 'M 模型误读(生成端可修)', 'E': 'E 测试库语义差(原库同结果;选键/去重写法可修)', 'C': 'C 标注习惯(对齐可修,上限受标注自洽率约 73% 限)',
        'A': 'A 问句歧义(难修)', 'G': 'G gold 错(不可修,除非抄错)'}
for c in 'MECAG':
    extra = ''
    if c == 'G': extra = f'  其中继承前轮 gold 错 {cas[("G","gold")]},可商榷 {bl}'
    if c == 'M': extra = f'  其中源自自己前轮误读 {cas[("M","own")]}'
    print(f'      {name[c]:<44}{pp(C[c])}{extra}')
fix_gen = C['M'] + C['E'] + C['C']
print(f'\n[3] 可修复轮合计:选择端 {len(has)} + 生成端(M+E+C){fix_gen} = {len(has)+fix_gen} 轮 = {100*(len(has)+fix_gen)/N:.2f}pp;'
      f'难修 A {C["A"]} / 不可修 G {C["G"]}(严格 {C["G"]-bl})')
# 对话级
D = defaultdict(list)
for k in keys: D[k[0]].append(k)
fail = {d: [k for k in ks if not DEP[k]] for d, ks in D.items() if any(not DEP[k] for k in ks)}
def dcls(ws):
    if any(k in LAB and LAB[k]['cls'] == 'G' for k in ws): return 'G'
    if all(k not in LAB for k in ws): return 'SEL'
    if any(k in LAB and LAB[k]['cls'] == 'A' for k in ws): return 'A'
    return 'GEN'
dc = Counter(dcls(ws) for ws in fail.values())
nd = len(D)
print(f'\n[4] 对话级:{nd} 段,失败 {len(fail)} 段(IM-TS {100*(nd-len(fail))/nd:.2f})')
print(f'      全部错轮都是"池内有正解"(纯选择端)   {dc["SEL"]:>4} 段 {100*dc["SEL"]/nd:5.2f}pp')
print(f'      含池内无正解轮,且只涉及 M/E/C       {dc["GEN"]:>4} 段 {100*dc["GEN"]/nd:5.2f}pp')
print(f'      含 A(无 G)                         {dc["A"]:>4} 段 {100*dc["A"]/nd:5.2f}pp')
print(f'      含 G 轮(IM 不可修)                  {dc["G"]:>4} 段 {100*dc["G"]/nd:5.2f}pp')
nwrong = Counter(min(len(ws), 4) for ws in fail.values())
print('      失败对话错轮数分布:' + ' / '.join(f'{"≥4" if a == 4 else a} 轮错 {b} 段' for a, b in sorted(nwrong.items())))
json.dump(dict(has=[list(k) for k in has], no={f'{k[0]}|{k[1]}': LAB[k]['cls'] for k in no}),
          open('src/experiments/e163_first_error/fixability.json', 'w'), ensure_ascii=False)
