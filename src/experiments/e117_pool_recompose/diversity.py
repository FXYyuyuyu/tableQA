#!/usr/bin/env python3
"""e117 附加测量:各候选池的多样性与独有正解(不看分数,只看池里有多少可收割的空间)。
指标:oracle / 独有正解轮(恰一条对)/ 每条候选的独有正解 / 相对现役池的新增覆盖 /
平均执行结果簇数 / 两两同错率 / 未收割差距(oracle − 该池收空版 QM-TS)。"""
import json, os, sys, itertools
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, '/data/fxy/workspace/text2sql-multiturn-GPT/src/experiments/e112_single_decision')
import ev as E

EXTRA = json.load(open(os.path.join(HERE, 'extra_channels.json'), encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
NAMES = [c['name'] for c in R[0]['cands']] + list(EXTRA)
IDX = {n: i for i, n in enumerate(NAMES)}
NOTHINK = {'e005_full_qwen', 'e007_mult_qwen', 'e117b_edit'}


def sig_job(a):
    sql, db = a
    e = E.executor.run(sql or '', db)
    if e.status != 'ok': return a, None
    rows = tuple(sorted(map(tuple, e.rows), key=repr)); cols = tuple(c.lower() for c in e.columns)
    return a, ((rows, len(cols)) if rows else ((), cols), cols)


SQ = [[c['sql'] or '' for c in r['cands']] + [EXTRA[n]['sql'].get(str(t), '') for n in EXTRA] for t, r in enumerate(R)]
TS = [[bool(c['ts']) for c in r['cands']] + [bool(EXTRA[n]['ts'].get(str(t), False)) for n in EXTRA] for t, r in enumerate(R)]
jobs = sorted({(SQ[t][i], R[t]['db_id']) for t in range(N) for i in range(len(NAMES))})
with ProcessPoolExecutor(max_workers=20) as ex:
    EX = dict(ex.map(sig_job, jobs, chunksize=64))
SIG = [[(EX[(SQ[t][i], R[t]['db_id'])] or (None, None))[0] for i in range(len(NAMES))] for t in range(N)]
COL = [[(EX[(SQ[t][i], R[t]['db_id'])] or (None, None))[1] for i in range(len(NAMES))] for t in range(N)]
FRM = [[float(E.SIGN @ E.form(SQ[t][i])) for i in range(len(NAMES))] for t in range(N)]


def pick(t, sub):
    g = defaultdict(list)
    for i in sub:
        if SIG[t][i] is not None: g[SIG[t][i]].append(i)
    if not g: return sub[0]
    s = max(g, key=lambda s: (len(g[s]), -min(g[s]))); mem = g[s]
    if len(mem) < 2: return min(mem)
    lv = [i for i in mem if COL[t][i] is not None]
    if len(lv) >= 2:
        cc = Counter(COL[t][i] for i in lv); top = max(cc.items(), key=lambda kv: kv[1])[0]
        lv = [i for i in lv if COL[t][i] == top]
    else: lv = mem
    return max(lv, key=lambda i: (FRM[t][i], -i))


CUR = tuple(sorted(IDX[n] for n in ['e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed',
                                    'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval', 'NL_only']))


def report(sub):
    qm = 100 * sum(TS[t][pick(t, sub)] for t in range(N)) / N
    orc_t = [t for t in range(N) if any(TS[t][i] for i in sub)]
    solo = [t for t in orc_t if sum(TS[t][i] for i in sub) == 1]
    per = Counter()
    for t in solo:
        per[next(i for i in sub if TS[t][i])] += 1
    new = sum(1 for t in orc_t if not any(TS[t][i] for i in CUR))
    clus = sum(len({SIG[t][i] for i in sub if SIG[t][i] is not None}) for t in range(N)) / N
    ag = []
    for a, b in itertools.combinations(sub, 2):
        bw = sum(1 for t in range(N) if (not TS[t][a]) and (not TS[t][b]) and SIG[t][a] == SIG[t][b])
        we = sum(1 for t in range(N) if (not TS[t][a]) or (not TS[t][b]))
        ag.append(bw / max(we, 1))
    nt = sum(1 for i in sub if NAMES[i] in NOTHINK)
    return dict(qm=qm, oracle=100 * len(orc_t) / N, solo=len(solo), solo_pct=100 * len(solo) / N,
                per={NAMES[i]: c for i, c in per.most_common()}, new_cover=new,
                clusters=clus, agree=100 * sum(ag) / len(ag), think=len(sub) - nt, nothink=nt)


POOLS = {
    '现役 8 条': ['e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed',
              'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval', 'NL_only'],
    '6 条 + 两条新路线': ['e055_retr_k6', 'e057_retr_embed', 'e005_full_qwen', 'e007_mult_qwen',
                   'e020_think_iso_retrieval', 'NL_only', 'e117a_linkprune', 'e117b_edit'],
    '半展开半不展开(4:4)': ['e055_retr_k6', 'e057_retr_embed', 'e020_think_iso_retrieval', 'e115b_first_pool_form',
                     'e005_full_qwen', 'e007_mult_qwen', 'NL_only', 'e117b_edit'],
    '现役 8 条 + 两条新路线(10)': ['e055_retr_k6', 'e054_retrieval', 'e056_retr_k8', 'e057_retr_embed',
                          'e005_full_qwen', 'e007_mult_qwen', 'e020_think_iso_retrieval', 'NL_only',
                          'e117a_linkprune', 'e117b_edit'],
    '全部 11 条(上限)': list(NAMES),
}
print(f"{'池':<26}{'条数':>4}{'QM-TS':>8}{'oracle':>8}{'未收割':>8}{'独有正解轮':>10}{'新增覆盖':>8}{'平均簇数':>8}{'同错率':>8}{'展开:不展开':>10}")
out = {}
for nm, ch in POOLS.items():
    sub = tuple(sorted(IDX[c] for c in ch)); d = report(sub); out[nm] = d
    ratio = f"{d['think']}:{d['nothink']}"
    solo_s = f"{d['solo']}({d['solo_pct']:.1f}%)"
    print(f"{nm:<28}{len(ch):>4}{d['qm']:>8.2f}{d['oracle']:>8.2f}{d['oracle']-d['qm']:>8.2f}"
          f"{solo_s:>12}{d['new_cover']:>8}{d['clusters']:>8.2f}{d['agree']:>7.1f}%{ratio:>10}")
print('\n每条候选贡献的独有正解(该池中只有它对的轮数):')
for nm, d in out.items():
    print(f"  {nm:<26}" + ', '.join(f'{k} {v}' for k, v in d['per'].items()))
json.dump(out, open(os.path.join(HERE, 'diversity.json'), 'w'), ensure_ascii=False, indent=1)
print('\n写出 diversity.json')
