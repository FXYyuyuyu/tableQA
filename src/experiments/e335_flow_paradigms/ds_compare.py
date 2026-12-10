#!/usr/bin/env python3
"""e335 用户 11-04 晚第 3 点(零 GPU):SParC 与 CoSQL 对骨架 / 动作检索响应相反的原因。追问轮，按四类假设各出一组可比量:
  S schema 复杂度：库表数、gold 用表数
  C 上下文：轮次深度、问句词数
  A 标注风格(gold→gold 转移):gold 改动成分数(0/1/2/3+)、上一轮 gold 成分被本轮保留比例、上一轮 gold 骨架与本轮骨架 Jaccard、动作分布
  F 修改自由度 / 接受空间(部署 7 链，只看上一轮本链预测与 gold 执行一致的"历史对"轮):
     本链动作(上一轮预测→本轮预测)= gold 动作时本轮正确率(动作对 ⇒ 还剩多少错法);动作对时的错因(改动成分集合不同 / 成分同而内容不同);
     动作对的链之间执行结果种数(歧义)。
另导出抽样：动作对但错的轮(两数据集各 20)→ ds_compare_<sp>_samples.txt。用法:ds_compare.py <train|dev>"""
import os, sys, re, json, random
from collections import Counter, defaultdict
sp = sys.argv[1]
sys.path.insert(0, 'src/experiments/e335_flow_paradigms')
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
exec(open('src/experiments/e335_flow_paradigms/diag_retr.py').read().split("ds = sys.argv[1]")[0])   # imports
import sqlglot
from sqlglot import exp
from delta_parts import parts, action
NT = {}
for f in ('data/sparc/tables.json', 'data/cosql/tables.json', 'data/cosql_dataset/tables.json'):
    if os.path.exists(f):
        for d in json.load(open(f)): NT[d['db_id']] = len(d['table_names_original'])
TOK = lambda s: set(re.findall(r'[a-z_]+|[<>=!]+|\(|\)|\*', (s or '').lower()))
J = lambda a, b: len(a & b) / max(1, len(a | b))
_SK = {}
def sk(s):
    if s not in _SK: _SK[s] = TR.skeletonize(s)
    return _SK[s]
ntab = lambda s: len(set(re.findall(r'\b(?:from|join)\s+([a-z_0-9]+)', (s or '').lower())))
OUT = open(f'src/experiments/e335_flow_paradigms/ds_compare_{sp}_samples.txt', 'w')
RES = {}
for ds in ('sparc', 'cosql'):
    sys.argv = ['x', ds, sp]
    src = open('src/experiments/e335_flow_paradigms/multi_dm.py').read().split('FT = [')[0].replace("NEW = {'lf': 'linkfirst', 'sg': 'subgoal'}", "NEW = {}")
    exec(src, globals())
    key = lambda t: (str(t.get('did', t.get('dialog_id'))), int(t.get('tid', t.get('turn_id'))))
    IX = {key(t): i for i, t in enumerate(A)}
    R = defaultdict(list); F = Counter(); amb = []; samp = []
    for i, t in enumerate(A):
        d, j = key(t)
        if j == 0: continue
        p = IX.get((d, j - 1))
        if p is None: continue
        pg, cg = A[p]['gold'], t['gold']
        R['库表数'].append(NT.get(t['db'], 0)); R['gold 用表'].append(ntab(cg)); R['轮次'].append(j); R['问句词数'].append(len(t['q'].split()))
        a, b = parts(pg), parts(cg)
        if a and b:
            ch = [k for k in a if a[k] != b[k]]; R['gold 改动成分数'].append(len(ch)); F['n%s' % min(3, len(ch))] += 1
            kept = [k for k in a if a[k] and a[k] == b[k] and k != 'FROM']; R['非空成分保留率'].append(len(kept) / max(1, sum(1 for k in a if a[k] and k != 'FROM')))
            R['WHERE 合取项保留率'].append(len(a['WHERE'] & b['WHERE']) / len(a['WHERE']) if a['WHERE'] else float('nan'))
            R['骨架 Jaccard'].append(J(TOK(sk(pg)), TOK(sk(cg))))
        ga = action(pg, cg); F['act_' + ga] += 1
        clus = Counter()
        for k in range(7):
            c, pc = t['cands'][k], A[p]['cands'][k]
            if not pc['ok']: continue                                   # 只看本链历史对的轮
            pa = action(pc['sql'], c['sql']); F['hist_ok'] += 1
            if pa == ga:
                F['act_ok'] += 1; F['act_ok_right'] += c['ok']
                if not c['ok']:
                    x, y, z = parts(pc['sql']), parts(c['sql']), b
                    if x and y and z:
                        cs1 = {kk for kk in x if x[kk] != y[kk]}; cs2 = {kk for kk in a if a[kk] != z[kk]} if a else set()
                        F['err_partset' if cs1 != cs2 else 'err_content'] += 1
                        if cs1 == cs2:
                            for kk in cs1:
                                if y[kk] != z[kk]: F['err_in_' + kk] += 1
                    samp.append((t, c['sql'], pc['sql'], A[p]['gold'], ga))
                e = S.exq(c['sql'], t['db']); clus[e['sig'] if e else None] += 1
            else: F['act_bad'] += 1; F['act_bad_right'] += c['ok']
        if sum(clus.values()) >= 2: amb.append(len(clus))
    RES[ds] = (R, F, amb)
    random.seed(0)
    OUT.write(f'######## {ds} {sp}:动作对(本链历史对)但本轮错，抽样 20\n')
    for t, s, ps, pg, ga in random.sample(samp, min(20, len(samp))):
        OUT.write(f'[{t["db"]}] 动作 {ga}\n  上一问 gold: {pg}\n  上一轮本链: {ps}\n  本问: {t["q"]}\n  本轮本链: {s}\n  本轮 gold: {t["gold"]}\n\n')
import math
mean = lambda v: sum(x for x in v if not math.isnan(x)) / max(1, sum(1 for x in v if not math.isnan(x)))
print(f'######## {sp} 追问：SParC vs CoSQL')
for k in RES['sparc'][0]:
    print(f'  {k:16s} SParC {mean(RES["sparc"][0][k]):6.3f} | CoSQL {mean(RES["cosql"][0][k]):6.3f}')
for ds in ('sparc', 'cosql'):
    R, F, amb = RES[ds]; n = len(R['gold 改动成分数'])
    print(f'  [{ds}] gold 改动成分数分布 0/1/2/3+:' + ' / '.join(f'{100 * F["n%d" % c] / n:.1f}' for c in range(4)))
    na = sum(v for k, v in F.items() if k.startswith('act_') and k[4:].isupper())
    print(f'  [{ds}] gold 动作:' + ' '.join(f'{k[4:]} {100 * v / na:.1f}' for k, v in sorted(F.items(), key=lambda x: -x[1]) if k.startswith('act_') and k[4:].isupper()))
    print(f'  [{ds}] 历史对的链-轮 {F["hist_ok"]};动作 = gold 动作 {100 * F["act_ok"] / F["hist_ok"]:.1f}%;动作对时正确 {100 * F["act_ok_right"] / F["act_ok"]:.1f}%,动作错时正确 {100 * F["act_bad_right"] / max(1, F["act_bad"]):.1f}%')
    e = F['err_partset'] + F['err_content']
    print(f'  [{ds}] 动作对但错 {F["act_ok"] - F["act_ok_right"]}:改动成分集合不同 {100 * F["err_partset"] / max(1, e):.1f}% / 成分同内容不同 {100 * F["err_content"] / max(1, e):.1f}%'
          f'(内容错落在 ' + ' '.join(f'{k[7:]} {v}' for k, v in F.items() if k.startswith('err_in_')) + ')')
    print(f'  [{ds}] 动作对的链(≥2)之间执行结果种数均值 {sum(amb) / max(1, len(amb)):.2f}(1 = 全一致),>1 的轮占 {100 * sum(x > 1 for x in amb) / max(1, len(amb)):.1f}%')
