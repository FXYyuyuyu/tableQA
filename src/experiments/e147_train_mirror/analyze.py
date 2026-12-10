#!/usr/bin/env python3
"""e147:train 镜像集上复现 e146 的全部分析。正确性 = 原库执行结果(行多重集 + 列数)与 gold 一致;
选择层 = 收空层数票(完整栈的剪枝/修复用了 train 标注,在镜像集上会泄漏,故不用)。"""
import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src'); sys.path.insert(0, 'src/experiments/e112_single_decision')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
import ev as E
from eval.evaluation import Evaluator, build_valid_col_units, rebuild_sql_val, rebuild_sql_col, build_foreign_key_map_from_json
from eval.process_sql import get_schema, Schema, get_sql
RUNS = {'e055首轮池': 'e147_e055fp', '两步规划': 'e147_plan2', '编辑式': 'e147_edit', 'e057首轮池': 'e147_e057fp',
        'e005': 'e147_e005', 'e007': 'e147_e007', '链式改写v2': 'e147_chainrw_v2', '编辑词表': 'e147_compedit'}
ALLIN = 'e147_allin'
TR = {}
for n, r in list(RUNS.items()) + [('全合一', ALLIN)]:
    p = f'src/runs/{r}/traces.jsonl'
    if not os.path.exists(p): continue
    d = {}
    for l in open(p, encoding='utf-8'):
        t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
    TR[n] = d
NM = [n for n in RUNS if n in TR]
keys = sorted(set.intersection(*[set(TR[n]) for n in NM]), key=lambda k: (k[0], k[1]))
print(f'可用候选 {len(NM)}/8,共同轮次 {len(keys)}' + (',全合一可用' if '全合一' in TR else ''))
META = {k: TR[NM[0]][k] for k in keys}
sql = lambda n, k: (TR[n][k]['pred_sql'] or '').strip()
def sj(a):
    s, db = a
    e = E.executor.run(s or '', db)
    if e.status != 'ok': return a, (None, None)
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, (((rows, len(cols)) if rows else ((), cols)), cols)
jobs = {(sql(n, k), META[k]['db_id']) for n in TR for k in keys if k in TR[n]} | {(META[k]['gold'], META[k]['db_id']) for k in keys}
with ProcessPoolExecutor(max_workers=20) as ex: EXE = dict(ex.map(sj, sorted(jobs), chunksize=64))
GS = {k: EXE[(META[k]['gold'], META[k]['db_id'])][0] for k in keys}
SIG = lambda n, k: EXE[(sql(n, k), META[k]['db_id'])][0]
COL = lambda n, k: EXE[(sql(n, k), META[k]['db_id'])][1]
ok = lambda n, k: SIG(n, k) is not None and SIG(n, k) == GS[k]
def pick(k, pool):
    g = defaultdict(list)
    for n in pool:
        if SIG(n, k) is not None: g[SIG(n, k)].append(n)
    if not g: return pool[0]
    s = max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s]))); mem = g[s]
    if len(mem) < 2: return mem[0]
    lv = [n for n in mem if COL(n, k) is not None]
    if len(lv) >= 2:
        top = Counter(COL(n, k) for n in lv).most_common(1)[0][0]; lv = [n for n in lv if COL(n, k) == top]
    else: lv = mem
    return max(lv, key=lambda n: (float(E.SIGN @ E.form(sql(n, k))), -pool.index(n)))
N = len(keys)
DLG = defaultdict(list)
for k in keys: DLG[k[0]].append(k)
DD = dataset_dir('sparc'); KM = build_foreign_key_map_from_json(os.path.join(DD, 'tables.json')); EVA = Evaluator(); SCH = {}
def hardness(k):
    db = META[k]['db_id']
    if db not in SCH: SCH[db] = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    try: return EVA.eval_hardness(get_sql(SCH[db], META[k]['gold']))
    except Exception: return 'unk'
HD = {k: hardness(k) for k in keys}
DEPTH = lambda k: ('首轮', '轮1', '轮2', '轮3+')[min(k[1], 3)]
PK = {k: pick(k, NM) for k in keys}; VOTE = {k: ok(PK[k], k) for k in keys}
acc = lambda f: 100 * sum(f(k) for k in keys) / N
print('\n(1) 单链(原库执行一致)')
for n in NM + (['全合一'] if '全合一' in TR else []):
    kk = [k for k in keys if k in TR[n]]
    print(f'  {n:<10} {100*sum(ok(n,k) for k in kk)/len(kk):6.2f}' + ('  ← 全合一对照' if n == '全合一' else ''))
vq = acc(lambda k: VOTE[k]); orc = acc(lambda k: any(ok(n, k) for n in NM))
im = 100 * sum(all(VOTE[k] for k in v) for v in DLG.values()) / len(DLG)
print(f'  池(收空层数票):QM {vq:.2f} / IM {im:.2f};pass@{len(NM)} {orc:.2f};收割率 {100*vq/orc:.1f}%')
print('\n(2) pass@k 曲线(贪心)')
ch = []; left = list(NM)
while left:
    b = max(left, key=lambda n: sum(any(ok(m, k) for m in ch + [n]) for k in keys))
    ch.append(b); left.remove(b); print(f'  k={len(ch)} +{b:<10} {acc(lambda k: any(ok(m, k) for m in ch)):6.2f}')
print('\n(3) 按难度')
print(f'{"难度":<8}{"轮":>5}{"全对":>8}{"分歧":>8}{"全错":>8}{"分歧里数票选对":>14}{"最强单链":>10}{"数票":>7}')
for h in ('easy', 'medium', 'hard', 'extra'):
    idx = [k for k in keys if HD[k] == h]
    if not idx: continue
    c = [sum(ok(n, k) for n in NM) for k in idx]; part = [k for k, x in zip(idx, c) if 0 < x < len(NM)]
    best = max(100 * sum(ok(n, k) for k in idx) / len(idx) for n in NM)
    print(f'{h:<8}{len(idx):>5}{100*sum(x==len(NM) for x in c)/len(idx):>7.1f}%{100*len(part)/len(idx):>7.1f}%{100*sum(x==0 for x in c)/len(idx):>7.1f}%'
          f'{100*sum(VOTE[k] for k in part)/max(len(part),1):>13.1f}%{best:>10.1f}{100*sum(VOTE[k] for k in idx)/len(idx):>7.1f}')
print('\n(4) 留一(收空层)+ 独有正解 + 同错率')
for n in NM:
    rest = [m for m in NM if m != n]
    q = acc(lambda k: ok(pick(k, rest), k)); o = acc(lambda k: any(ok(m, k) for m in rest))
    solo = sum(1 for k in keys if ok(n, k) and not any(ok(m, k) for m in rest))
    bw = [sum(1 for k in keys if not ok(n, k) and not ok(m, k) and SIG(n, k) is not None and SIG(n, k) == SIG(m, k)) /
          max(sum(1 for k in keys if not ok(n, k) or not ok(m, k)), 1) for m in rest]
    print(f'  {n:<10} 去掉后 ΔQM {q-vq:+5.2f}  Δpass {o-orc:+5.2f}  独有 {solo:>3}  同错率 {100*sum(bw)/len(bw):5.1f}%')
print('\n(5) 全错轮失败模式')
AW = [k for k in keys if not any(ok(n, k) for n in NM)]
print(f'  全错 {len(AW)} 轮 = {100*len(AW)/N:.1f}%;按深度 ' + ' '.join(f'{d} {100*sum(DEPTH(k)==d for k in AW)/max(sum(DEPTH(k)==d for k in keys),1):.1f}%' for d in ('首轮','轮1','轮2','轮3+')))
fu = [k for k in AW if k[1] > 0]
cas = sum(1 for k in fu if not VOTE.get((k[0], k[1] - 1), True))
base = sum(1 for k in keys if k[1] > 0 and not VOTE.get((k[0], k[1] - 1), True)) / max(sum(1 for k in keys if k[1] > 0), 1)
print(f'  追问轮全错中上一轮数票已错 {100*cas/max(len(fu),1):.1f}%(全体追问轮 {100*base:.1f}%)')
comp = Counter(); combos = Counter()
for k in AW:
    db = META[k]['db_id']; sc = SCH.get(db) or Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite'))); SCH[db] = sc
    try: g = get_sql(sc, META[k]['gold'])
    except Exception: continue
    g = rebuild_sql_col(build_valid_col_units(g['from']['table_units'], sc), rebuild_sql_val(g), KM[db])
    best = None
    for n in NM:
        try: p = get_sql(sc, sql(n, k))
        except Exception: continue
        p = rebuild_sql_col(build_valid_col_units(p['from']['table_units'], sc), rebuild_sql_val(p), KM[db])
        EVA.eval_exact_match(p, g); f = {x: v['f1'] for x, v in EVA.partial_scores.items()}
        if best is None or sum(f.values()) > sum(best.values()): best = f
    if best is None: combos['全部无法解析'] += 1; continue
    bad = sorted(x for x, v in best.items() if v < 1 and '(no' not in x)
    for x in bad: comp[x] += 1
    combos['+'.join(bad) or '部件全对(差在 FROM/JOIN 或值)'] += 1
print('  最接近候选错在:' + ' / '.join(f'{x} {v}' for x, v in comp.most_common(6)))
print('  常见组合:' + ' / '.join(f'{x} {v}' for x, v in combos.most_common(5)))
print('\n(6) 类型切片:最强单链是谁、数票胜过它多少')
for dim, f in (('难度', lambda k: HD[k]), ('深度', DEPTH)):
    groups = defaultdict(list)
    for k in keys: groups[f(k)].append(k)
    for g, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(idx) < 25: continue
        acc_n = {n: 100 * sum(ok(n, k) for k in idx) / len(idx) for n in NM}
        b = max(acc_n, key=acc_n.get)
        print(f'  {dim}={g:<8}最强 {b:<10}{acc_n[b]:6.1f}  数票 {100*sum(VOTE[k] for k in idx)/len(idx):6.1f}')
json.dump({'keys': keys, 'allwrong': AW}, open('src/experiments/e147_train_mirror/analysis_keys.json', 'w'), ensure_ascii=False)
