#!/usr/bin/env python3
"""e248 上界诊断评估:e248_O7 / e248_OC 对 e216_e055fp_firstA(train 镜像集,官方语义)。
报:首轮逐字一致(引擎核对);追问单链 改对/改错;分 全部 / 干净历史(两边本链上一轮 SQL 相同且答对)/ e216A OPERATION 与 gold 差分不一致的轮;
另报改对轮里被纠正的是哪些成分(gold 差分标签)。用法:eval_oracle.py e248_O7 e248_OC"""
import json, os, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e248_ops_check', 'src/experiments/e193_baserate', 'src/experiments/e149_oracle_anatomy']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import opdiff as O
BASE = 'e216_e055fp_firstA'


def judge(a):
    import nodistinct as N
    from transform_probe import canon
    s, g, db = a; p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def load(r): return {(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))}


def main():
    A = load(BASE); keys = sorted(A, key=lambda k: (int(k[0]), k[1]))
    for tag in sys.argv[1:]:
        B = load(tag)
        same0 = sum((A[k]['pred_sql'] or '') == (B[k]['pred_sql'] or '') for k in keys if k[1] == 0); n0 = sum(k[1] == 0 for k in keys)
        fo = [k for k in keys if k[1] > 0]
        jobs = [(A[k]['pred_sql'] or '', A[k]['gold'], A[k]['db_id']) for k in keys] + [(B[k]['pred_sql'] or '', B[k]['gold'], B[k]['db_id']) for k in keys]
        with ProcessPoolExecutor(20) as ex: R = list(ex.map(judge, jobs, chunksize=16))
        oa = dict(zip(keys, R[:len(keys)])); ob = dict(zip(keys, R[len(keys):]))
        def wl(S): return sum(ob[k] and not oa[k] for k in S), sum(oa[k] and not ob[k] for k in S), len(S)
        clean = [k for k in fo if (A[(k[0], k[1] - 1)]['pred_sql'] or '') == (B[(k[0], k[1] - 1)]['pred_sql'] or '') and oa[(k[0], k[1] - 1)]]
        opbad = []
        for k in fo:
            L = O.diff(O.comp(A[(k[0], k[1] - 1)]['gold']), O.comp(A[k]['gold']))
            if L is not None and O.model_op(A[k].get('response')) not in O.op7(L)[1]: opbad.append(k)
        print(f'== {tag}:首轮逐字一致 {same0}/{n0};追问单链 {100*sum(oa[k] for k in fo)/len(fo):.2f} → {100*sum(ob[k] for k in fo)/len(fo):.2f}')
        for nm, S in (('全部追问', fo), ('干净历史', clean), ('e216A 操作判错', opbad)):
            w, l, m = wl(S); print(f'   {nm:<10} {m:>4} 轮  改对/改错 {w}/{l}  净 {w - l:+d}({100*(w-l)/max(m,1):+.2f}pp)  原正确率 {100*sum(oa[k] for k in S)/max(m,1):.1f}%')
        fixed = Counter()
        for k in fo:
            if ob[k] and not oa[k]:
                L = O.diff(O.comp(A[(k[0], k[1] - 1)]['gold']), O.comp(A[k]['gold'])) or {'?'}
                fixed.update(L)
        print('   改对轮的 gold 差分成分:', dict(fixed.most_common()))


if __name__ == '__main__':
    main()
