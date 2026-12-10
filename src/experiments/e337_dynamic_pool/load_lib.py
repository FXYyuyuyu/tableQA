#!/usr/bin/env python3
"""e337 第二部分(零 GPU):候选库 = src/runs 中确认 Qwen3-8B、不读池(无 opfirst_gate_pool / prev_hint_pool)、问句对齐的完整运行。
逐链按现役定义预处理(R1+R2+R4+去 CAST)、TS 判对、原库执行签名,存 lib_<ds>_<sp>.pkl:
  runs[k], ok[k][i](bool), sid[k][i](该轮执行签名编号,-1 = 执行失败/空),meta[i] = (did, tid, db)。
用法:load_lib.py <sparc|cosql> <train|dev>"""
import os, sys, json, pickle, hashlib
from concurrent.futures import ProcessPoolExecutor
os.environ.update(UGROUND='1', IXPREF='1', NOJ2='1', NOR4PREF='1')
sys.path.insert(0, 'src/experiments/e331_divergence_repair')
from diag import S, labels, prep, NP
ds, sp = sys.argv[1], sys.argv[2]
DSN = {'sparc': 'SParC', 'cosql': 'CoSQL'}[ds]
SCAN = json.load(open('src/experiments/e337_dynamic_pool/run_scan.json'))
POOLKEYS = ('opfirst_gate_pool', 'prev_hint_pool')
if sp == 'dev':
    base = json.load(open(f'src/experiments/e273_select_train/cache_dev_{"e329cr" if ds == "cosql" else "e329sr"}.json'))
    meta = [(str(t['did']), str(t['tid']), t['db'], t['gold'], t['q']) for t in base]
else:
    P0 = pickle.load(open(f'src/experiments/e337_dynamic_pool/pool_{ds}_train.pkl', 'rb'))
    meta = [(str(t['did']), str(t['tid']), t['db'], t['gold'], t['q']) for t in P0]
DEPLOY = {('sparc', 'train'): 'e216_e055fp_firstA,e318t_plan1,e147_edit,e170_shapefirst_vhfollow,e147_e005,e318t_a7ng,e147_chainrw_v2',
          ('cosql', 'train'): ','.join('e326t_' + c for c in 'e055fp_lesson plan1 edit e170fix e005 a7ng chainrw'.split()),
          ('sparc', 'dev'): 'e316r_e215d_e055fp_lessonfirst,e318d_plan1,e316r_e139_edit,e316r_e224d_e170_fix,e316r_e139_e005,e313d_p5,e316r_e142_chainrw_bankv2',
          ('cosql', 'dev'): 'e316c_e055fp_lesson,e318c_plan1,e316c_edit,e316c_e170fix,e316c_e005,e318c_a7ng,e316c_chainrw'}[(ds, sp)].split(',')
runs = list(DEPLOY)
for r, v in sorted(SCAN.items()):
    if r in DEPLOY: continue
    if v['split'] != f'{ds}_{sp}' or v['model'] != 'Qwen3-8B': continue
    if any(v.get('cfg', {}).get(k) for k in POOLKEYS): continue
    runs.append(r)
# 去重(逐字相同的运行)+ 问句对齐
seen = {}; keep = []; raws = {}
for r in runs:
    tr = {(str(t['dialog_id']), str(t['turn_id'])): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))}
    if any(k[:2] not in tr for k in [m[:2] for m in meta]): continue
    mis = sum(1 for m in meta if tr[m[:2]].get('question', m[4]).strip() != m[4].strip())
    if mis > 0.01 * len(meta): print(f'  跳过 {r}:问句不齐 {mis}', flush=True); continue
    seq = [tr[m[:2]].get('pred_sql') or '' for m in meta]
    h = hashlib.md5('\n'.join(seq).encode()).hexdigest()
    if h in seen: continue
    seen[h] = r; keep.append(r); raws[r] = seq
print(f'{ds} {sp}:候选库 {len(keep)} 条(8B 不读池 {len(runs)} 条,去重/对齐后)', flush=True)


def _p(a): return a, prep(*a)


def _x(a):
    sql, db = a
    e = S.exq(sql, db) if sql else None
    return a, (hashlib.md5(repr(e['sig']).encode()).hexdigest() if e else None)


pairs = sorted({(raws[r][i], meta[i][2]) for r in keep for i in range(len(meta)) if raws[r][i]})
print(f'  待预处理 {len(pairs)}', flush=True)
with ProcessPoolExecutor(NP) as ex: PR = dict(ex.map(_p, pairs, chunksize=64))
sqls = {r: [PR[(raws[r][i], meta[i][2])][0] if raws[r][i] else '' for i in range(len(meta))] for r in keep}
items = {(sqls[r][i], meta[i][3], meta[i][2]) for r in keep for i in range(len(meta)) if sqls[r][i]}
print(f'  待判对 {len(items)}', flush=True)
L = labels(f'{DSN} {sp}', items)
xs = sorted({(sqls[r][i], meta[i][2]) for r in keep for i in range(len(meta)) if sqls[r][i]})
print(f'  待执行 {len(xs)}', flush=True)
with ProcessPoolExecutor(NP) as ex: XS = dict(ex.map(_x, xs, chunksize=64))
ok, sid = [], []
for r in keep:
    o, s = [], []
    for i, m in enumerate(meta):
        q = sqls[r][i]
        o.append(bool(q) and L.get((q, m[3], m[2]), False))
        s.append(XS.get((q, m[2])) if q else None)
    ok.append(o); sid.append(s)
pickle.dump(dict(runs=keep, ok=ok, sig=sid, sql=sqls, meta=[m[:3] for m in meta], cfg={r: SCAN[r].get('cfg', {}) for r in keep}),
            open(f'src/experiments/e337_dynamic_pool/lib_{ds}_{sp}.pkl', 'wb'))
print(f'  完成 -> lib_{ds}_{sp}.pkl', flush=True)
