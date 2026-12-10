#!/usr/bin/env python3
"""e334 步骤 9(零 GPU,CoSQL dev,复刻栈近似):现役池(cache_dev_e329cr = e320 统一 sql 同步池)逐槽换入独立运行 witness / plain;
双槽:预先指定(train 同错率最高 0,3)与 train 最好(3,7)。不重跑同步(新链历史为自身历史，其余链历史不随之改变)⇒ 近似;
校准：槽 7 换 witness 的近似 vs 已做完整同步的 cache_dev_e334cw7(复刻栈)与正式栈(QM-TS +0.30 / IM-TS ±0)。"""
import os, sys, json, itertools
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, 'src/experiments/e331_divergence_repair')
from diag import S, labels, prep, metr, NP

DSN = os.environ.get('DSN', 'CoSQL')                    # SParC:现役 e329sr 池(e313b 同步)
base = S.set_ctx(json.load(open(f'src/experiments/e273_select_train/cache_dev_{"e329cr" if DSN == "CoSQL" else "e329sr"}.json')))
BR = os.environ.get('RUNS', '').split(',') if os.environ.get('RUNS') else None   # 换底池(8 个运行名):候选按现役定义预处理 + 判对
sel = lambda T: [S.select(t, prune=False, use_route=False) for t in T]
W = sel(base); q0, i0, D0 = metr(base, [w['ok'] for w in W])


def _p(a): return a, prep(*a)


def chain(run):
    tr = {(str(t['dialog_id']), t['turn_id']): t['pred_sql'] or '' for t in map(json.loads, open(f'src/runs/{run}/traces.jsonl'))}
    raws = [(tr[(t['did'], t['tid'])], t['db']) for t in base]
    with ProcessPoolExecutor(NP) as ex: P = dict(ex.map(_p, sorted(set(raws)), chunksize=16))
    out = [dict(raw=r, sql=P[(r, db)][0], r4=P[(r, db)][1]) for r, db in raws]
    L = labels(f'{DSN} dev', {(c['sql'], t['gold'], t['db']) for c, t in zip(out, base)})
    for c, t in zip(out, base): c['ok'] = bool(c['sql']) and L.get((c['sql'], t['gold'], t['db']), False)
    return out


if BR:
    base = [dict(t, cands=[dict(c, slot=k) for k, c in enumerate(cs)]) for t, cs in zip(base, zip(*[chain(r) for r in BR]))]
    base = S.set_ctx(base); W = sel(base); q0, i0, D0 = metr(base, [w['ok'] for w in W])
NEW = {r: chain(r) for r in sys.argv[1:] or ['e334c_witness', 'e334c_plain']}
print('数据集', DSN)


def swap(sub, T0=base, W0=W, D00=D0, qa=q0, ia=i0):
    T = json.loads(json.dumps(T0))
    for i, t in enumerate(T):
        for k, r in sub.items():
            t['cands'][k] = dict(slot=k, raw='', sql='', r4=False, ok=False) if r is None else dict(NEW[r][i], slot=k)
    T = S.set_ctx(T); b = sel(T); q, im, D = metr(T, [x['ok'] for x in b])
    w = sum(y['ok'] and not x['ok'] for x, y in zip(W0, b)); l = sum(x['ok'] and not y['ok'] for x, y in zip(W0, b))
    dw = sum(all(o for _, o in D[d]) and not all(o for _, o in D00[d]) for d in D00); dl = sum(all(o for _, o in D00[d]) and not all(o for _, o in D[d]) for d in D00)
    return q - qa, im - ia, w, l, dw, dl


f = lambda r: f'{r[0]:+.2f}/{r[1]:+.2f}({r[2]}/{r[3]},{r[4]}/{r[5]})'
print(f'现役复刻栈 {q0:.2f}/{i0:.2f}')
for r in NEW: print(f'  {r} 单链 {100*sum(c["ok"] for c in NEW[r])/len(base):.1f}')
if DSN == 'CoSQL':
  cw = S.set_ctx(json.load(open('src/experiments/e273_select_train/cache_dev_e334cw7.json'))); bw = sel(cw); qw, iw, _ = metr(cw, [x['ok'] for x in bw])
  print(f'校准 槽7←witness:近似 {f(swap({7: "e334c_witness"}))} | 完整同步复刻栈 {qw-q0:+.2f}/{iw-i0:+.2f} | 正式栈 +0.30/+0.00', flush=True)
for k in range(8):
    line = f'槽{k} 单链 {100*sum(t["cands"][k]["ok"] for t in base)/len(base):5.1f} | 留一 {f(swap({k: None}))}'
    for r in NEW: line += f' | {r[5:]} {f(swap({k: r}))}'
    print(line, flush=True)
if len(NEW) >= 2:
    r1, r2 = list(NEW)[:2]
    for a, b, why in ((0, 3, '预先指定:train 同错率最高两槽'), (3, 7, 'train 双槽最好'), (7, 3, 'train 双槽最好(对调)')):
        print(f'双槽 {r1}→{a} {r2}→{b}({why}):{f(swap({a: r1, b: r2}))}', flush=True)
    R = [((a, b), swap({a: r1, b: r2})) for a, b in itertools.permutations(range(8), 2)]
    print(f'全部 56 种：ΔQM≥0 且 ΔIM>0 {sum(r[0] >= 0 and r[1] > 0 for _, r in R)}/56;ΔIM 均值 {sum(r[1] for _, r in R)/56:+.2f};最好 ' +
          ' '.join(f'{a}{b}:{f(r)}' for (a, b), r in sorted(R, key=lambda x: -x[1][1])[:3]))
