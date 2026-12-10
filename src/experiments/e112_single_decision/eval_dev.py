#!/usr/bin/env python3
"""e112 dev 评测(只运行一次;规则与启用信号由 calib_train.json 决定,见 PREREG.md)。
8B 缓存(8 候选,基线 = 部署收空版 71.40)与 27B 缓存(6 候选,基线 75.56)。
依次报告:基线 → R4(若 train 门通过)→ 证据改选(若 train 端到端门通过),各段与合计分别过 G1–G5。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import ev as E
import numpy as np
from t2sql.genutil import ex_correct

CAL = json.load(open(os.path.join(HERE, 'calib_train.json'), encoding='utf-8'))
o = CAL['ON']
ON = dict(neg_cues=set(o['neg_cues']), neg_inherit=set(o['neg_inherit']), neg_absent=o['neg_absent'],
          inherit_cells={tuple(c) for c in o['inherit_cells']}, chain=o['chain'], ground=o['ground'],
          A1=set(o['A1']), A2=set(o['A2']))
R4_ON, E2E_PASS = CAL['R4_ON'], CAL['E2E_PASS']
CACHES = [('8B', 'src/experiments/e081_contrastive/cache.jsonl', 71.40), ('27B', 'src/experiments/e103_newpool/cache27.jsonl', 75.56)]


def ex_job(args):
    sql, db = args
    return (sql, db), E.exsig(sql, db)


def ts_job(args):
    sql, gold, db = args
    return (sql, gold, db), bool(ex_correct(sql, gold, db))


def metrics(ok, dlg):
    d = defaultdict(list)
    for v, g in zip(ok, dlg): d[g].append(v)
    return 100 * ok.mean(), 100 * np.mean([all(v) for v in d.values()])


def compare(ok0, ok1, dlg, name):
    fix = int((ok1 & ~ok0).sum()); brk = int((~ok1 & ok0).sum())
    q0, i0 = metrics(ok0, dlg); q1, i1 = metrics(ok1, dlg)
    b = fix + brk; chi2 = (abs(fix - brk) - 1) ** 2 / b if b else 0.0
    rng = np.random.default_rng(0); dl = np.unique(dlg); idx = {g: np.where(dlg == g)[0] for g in dl}; ds = []
    for _ in range(2000):
        s = rng.choice(dl, len(dl)); ii = np.concatenate([idx[g] for g in s]); ds.append(100 * (ok1[ii].mean() - ok0[ii].mean()))
    ds = np.array(ds)
    gates = {'G1': q1 - q0 >= 0.25, 'G2': (fix / b > 0.5) if b else False, 'G3': i1 >= i0, 'G4': (ds > 0).mean() >= 0.90}
    print(f'  [{name}] QM-TS {q0:.2f} → {q1:.2f}({q1-q0:+.2f})  IM-TS {i0:.2f} → {i1:.2f}({i1-i0:+.2f})  '
          f'修好 {fix} / 改坏 {brk}  χ²={chi2:.2f}  95%CI [{np.percentile(ds,2.5):+.2f},{np.percentile(ds,97.5):+.2f}]  '
          f'P(Δ>0)={100*(ds>0).mean():.1f}%  ' + ' '.join(f'{k} {"PASS" if v else "FAIL"}' for k, v in gates.items()))
    return dict(qm0=q0, qm1=q1, im0=i0, im1=i1, fix=fix, brk=brk, chi2=chi2, p_pos=float((ds > 0).mean()),
                ci=[float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))], gates={k: bool(v) for k, v in gates.items()})


OUT = dict(ON=o, R4_ON=R4_ON, E2E_PASS=E2E_PASS)
for tag, path, expect in CACHES:
    R = [json.loads(l) for l in open(path, encoding='utf-8')]
    N = len(R); NC = len(R[0]['cands']); DLG = np.array([int(r['dialog_id']) for r in R])
    RS = [[E.r4_repair(c['sql'] or '', r['db_id']) if R4_ON else (c['sql'] or '', False) for c in r['cands']] for r in R]
    jobs = {(c['sql'] or '', r['db_id']) for r in R for c in r['cands']} | {(s, r['db_id']) for r, rs in zip(R, RS) for s, ch in rs if ch}
    tjobs = {(s, r['gold'], r['db_id']) for r, rs in zip(R, RS) for s, ch in rs if ch}
    with ProcessPoolExecutor(max_workers=20) as ex:
        EX = dict(ex.map(ex_job, sorted(jobs), chunksize=32))
        TSX = dict(ex.map(ts_job, sorted(tjobs), chunksize=4))

    def pools(use_r4):
        SQ, SIG, COL, FRM, TS = [], [], [], [], []
        for t, r in enumerate(R):
            sq, sg, cl, fr, ts = [], [], [], [], []
            for i, c in enumerate(r['cands']):
                s, ch = RS[t][i] if use_r4 else (c['sql'] or '', False)
                e = EX[(s, r['db_id'])]
                sq.append(s); sg.append(None if e is None else e[0]); cl.append(None if e is None else e[1])
                fr.append(float(E.SIGN @ E.form(s))); ts.append(TSX[(s, r['gold'], r['db_id'])] if ch else bool(c['ts']))
            SQ.append(sq); SIG.append(sg); COL.append(cl); FRM.append(fr); TS.append(ts)
        return SQ, SIG, COL, FRM, TS

    print(f'\n=== {tag}({N} 轮,{NC} 候选)===')
    SQ0, SIG0, COL0, FRM0, TS0 = pools(False)
    P0 = [E.select(SIG0[t], COL0[t], FRM0[t])[0] for t in range(N)]
    OK0 = np.array([TS0[t][P0[t]] for t in range(N)])
    print(f'  基线复现 QM-TS {100*OK0.mean():.2f}(预期 {expect:.2f})')
    assert abs(100 * OK0.mean() - expect) < 0.01, '基线未复现'
    res = dict(base=metrics(OK0, DLG))
    SQ, SIG, COL, FRM, TS = pools(R4_ON)
    SEL = [E.select(SIG[t], COL[t], FRM[t]) for t in range(N)]
    OK1 = np.array([TS[t][SEL[t][0]] for t in range(N)])
    n_fire = sum(ch for rs in RS for _, ch in rs)
    print(f'  R4 触发候选 {n_fire}(启用 {R4_ON})')
    if R4_ON: res['R4'] = compare(OK0, OK1, DLG, 'R4 单独')

    if E2E_PASS:
        POS = {(r['dialog_id'], r['turn_id']): t for t, r in enumerate(R)}
        DQ = defaultdict(dict)
        for r in R: DQ[r['dialog_id']][r['turn_id']] = r['question']
        newpick = [s[0] for s in SEL]; Kmem = {}; log = []; tiers = Counter(); ev = defaultdict(Counter)

        EXF = {}
        def exf(s, db):
            k = (s, db)
            if k not in EXF:
                e = E.executor.run(s or '', db)
                EXF[k] = None if e.status != 'ok' else (frozenset(map(tuple, e.rows)), len(e.rows))
            return EXF[k]
        order = sorted(range(N), key=lambda t: (int(R[t]['dialog_id']), R[t]['turn_id']))
        for t in order:
            r = R[t]; db = r['db_id']; q = r['question']
            tp = POS.get((r['dialog_id'], r['turn_id'] - 1))
            prev_sql = SQ[tp][newpick[tp]] if tp is not None else None
            Kp = Kmem.get(tp, [])
            w, j = SEL[t][0], SEL[t][1]
            qs = ' || '.join(DQ[r['dialog_id']][k].lower() for k in sorted(DQ[r['dialog_id']]) if k <= r['turn_id'])
            if j is None:
                K, _ = E.turn_K(ON, db, q, prev_sql, Kp, [E.atoms(SQ[t][w], db)]); Kmem[t] = K; tiers['第0级(无分歧)'] += 1
                continue
            votes, tier, K, dec = E.turn_votes(ON, db, q, qs, SQ[t][w], SQ[t][j], prev_sql, Kp, ex=lambda s: exf(s, db))
            Kmem[t] = K
            if tier: tiers[tier + '(进入)'] += 1
            if votes: tiers[tier + '(有证据)'] += 1
            sw = bool(votes) and all(v == +1 for _, v in votes)
            wo, jo = bool(TS[t][w]), bool(TS[t][j])
            for name, v in votes:
                ev[name]['投给次簇' if v > 0 else '投给胜出'] += 1
                if wo != jo: ev[name]['决定性且投对' if ((v > 0) == jo) else '决定性且投错'] += 1
                if sw: ev[name]['修好' if (jo and not wo) else ('改坏' if (wo and not jo) else '无影响')] += 1
            if sw: newpick[t] = j
            log.append(dict(t=t, dialog=r['dialog_id'], turn=r['turn_id'], tier=tier, dec=sorted(dec), votes=votes,
                            switch=sw, w_ok=wo, j_ok=jo))
        OK2 = np.array([TS[t][newpick[t]] for t in range(N)])
        print('  分级覆盖:', dict(tiers))
        for name, c in ev.items(): print(f'    {name:<12}' + '  '.join(f'{k} {v}' for k, v in c.items()))
        res['证据'] = compare(OK1, OK2, DLG, '证据改选(相对 R4 后)' if R4_ON else '证据改选')
        res['合计'] = compare(OK0, OK2, DLG, '合计(相对基线)')
        res['evidence'] = {k: dict(v) for k, v in ev.items()}; res['tiers'] = dict(tiers); res['log'] = log
    OUT[tag] = res

for part in ('R4', '证据', '合计'):
    if part in OUT['8B'] and part in OUT['27B']:
        d27 = OUT['27B'][part]['qm1'] - OUT['27B'][part]['qm0']
        OUT['8B'][part]['gates']['G5'] = bool(d27 >= 0)
        g = OUT['8B'][part]['gates']
        print(f'\n{part}:8B ' + ' '.join(f'{k} {"PASS" if v else "FAIL"}' for k, v in g.items()) + f'(27B Δ {d27:+.2f})'
              + (' → 全部 PASS' if all(g.values()) else ' → FAIL'))
json.dump(OUT, open(os.path.join(HERE, 'eval_dev.json'), 'w'), ensure_ascii=False, indent=1, default=str)
print('写出 eval_dev.json')
