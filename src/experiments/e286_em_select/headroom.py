#!/usr/bin/env python3
"""e286 IM-EM 选择端上界(零 GPU,dev 现役最优 e268):执行对(TS)但 EM 错的轮,池里(8 链候选,已过 R1/R2)有没有 EM 也对、TS 也对的候选;
是否与提交同一原库执行簇(= 只是簇内代表选择);只差写法的段中,逐轮换成这种候选能整段 EM 全对的段数(上界)。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
sys.path[:0] = [REPO, os.path.join(REPO, 'src'), os.path.join(REPO, 'src/experiments/e149_oracle_anatomy'), os.path.join(REPO, 'src/experiments/e184_sync_gate')]
from mtsql.common import bootstrap_paths; bootstrap_paths()
OUT = os.path.join(REPO, 'src/experiments/e160_shape_values/out')


def emj(a):
    import anatomy as A
    from eval.evaluation import Evaluator
    s, g, db = a
    try: return a, bool(Evaluator().eval_exact_match(A.parsed(s, db), A.parsed(g, db)))
    except Exception: return a, False


def main():
    import sync_run as SR
    R = [json.loads(l) for l in open(os.path.join(REPO, 'src/experiments/e081_contrastive/cache.jsonl'))]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    lines = [l.rstrip('\n') for l in open(f'{OUT}/pred_e268_B.sql', encoding='utf-8')]; it = iter(lines); PRED = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): PRED.append(next(it))
    TSF = {tuple(map(int, m)) for m in re.findall(r'EX fail\nid: (\d+)-(\d+)', open(f'{OUT}/dev_ts_e268_B.txt').read())}
    CJ = json.load(open(os.path.join(REPO, 'src/experiments/e268_value_audit/chan_eval_r2p.json')))
    CH = ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']
    K = [(int(r['dialog_id']), r['turn_id']) for r in R]
    jobs = sorted({(PRED[q], r['gold'], r['db_id']) for q, r in enumerate(R)} | {(CJ[f'e241_{c}']['sql'][str(q)] or '', r['gold'], r['db_id']) for q, r in enumerate(R) for c in CH})
    with ProcessPoolExecutor(20) as ex: EM = dict(ex.map(emj, jobs, chunksize=16))
    em = lambda s, q: EM[(s or '', R[q]['gold'], R[q]['db_id'])]
    c = Counter(); fix = {}
    for q, k in enumerate(K):
        tsok = k not in TSF
        if not tsok or em(PRED[q], q): continue
        c['执行对·EM 错'] += 1
        alts = [CJ[f'e241_{ch}']['sql'][str(q)] for ch in CH if CJ[f'e241_{ch}']['ts'][str(q)] and em(CJ[f'e241_{ch}']['sql'][str(q)], q)]
        if alts:
            c['池有 EM 且 TS 对的候选'] += 1; fix[q] = alts
            ss = SR.sig(PRED[q], R[q]['db_id'], 'sparc')
            c['其中与提交同原库执行簇'] += any(SR.sig(a, R[q]['db_id'], 'sparc') == ss for a in alts)
    D = defaultdict(list)
    for q, k in enumerate(K): D[k[0]].append(q)
    imem = sum(all(em(PRED[q], q) for q in v) for v in D.values())
    form = [d for d, v in D.items() if not all(em(PRED[q], q) for q in v) and all((K[q] not in TSF) or em(PRED[q], q) for q in v)]
    can = [d for d in form if all(em(PRED[q], q) or q in fix for q in D[d])]
    print(f'dev 现役最优:IM-EM {100*imem/len(D):.2f}({imem} 段);' + ', '.join(f'{a} {b}' for a, b in c.items()))
    print(f'只差写法的段 {len(form)};其中每个 EM 错轮都能在池里换到 EM+TS 都对的候选 {len(can)} 段 ⇒ 选择端 IM-EM 上限 +{100*len(can)/len(D):.2f}(超 Rose-20B 52.40 需 +{52.40*len(D)/100-imem:.0f} 段)')


if __name__ == '__main__':
    main()
