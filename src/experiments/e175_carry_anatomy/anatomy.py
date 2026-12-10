#!/usr/bin/env python3
"""e175:继承决定错(J5 定义)逐轮解剖——发生在哪、信息在哪。
对象:train 镜像部署式答案(简化数票 + H1b)与 dev 现役部署(pred_e160_A,含 H1b)。对每个"答错且有继承决定错"的追问轮拆:
  a 级联:本段上一轮部署答案已错(决定的参照系就不同);
  b 方向:各维度 模型保留/gold 改变 vs 模型改变/gold 保留;
  c 问句承接类型(问句线索:替换 what/how about / 缩小 of those / 计数 / 列属性 their X / 排序 / 其他);
  d 可由问句类型预测:gold 的决定是否等于 train 全量 gold 中同承接类型的多数决定(train 统计排除镜像对话);
  e 池内有正解(8 链任一对)⇒ 选择端可拿;
  f dev:与 e163 审读标签交叉(G/E/C/A/M)。"""
import json, os, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e158_calibration_hints', 'src/experiments/e171_shape_carry']
import anatomy as A
from blocs import load
from h1_rule import rewrite as h1b
from j5 import shape
from transform_probe import canon, run
from mtsql.data.loader import load_dialogues
DIMS = ('列', '分组', '排序条数', '形式')
CUE = [('替换(what/how about)', r'\b(what|how) about\b|\binstead\b'),
       ('缩小(of those/among)', r'\b(of|among|from) (those|these|them)\b|\bwhich (one )?of (those|these|them)\b|\bonly\b'),
       ('计数/聚合', r'\bhow many\b|\bcount\b|\bnumber of\b|\baverage\b|\btotal\b|\bsum\b'),
       ('列属性(their/its X)', r'\b(their|its|his|her)\b|\bshow (me )?(the )?\w+ (of|for)\b|\balso\b'),
       ('排序/极值', r'\border\b|\bsort\b|\bmost\b|\bleast\b|\bhighest\b|\blowest\b|\blargest\b|\bsmallest\b|\btop\b')]


def cue(q):
    for name, rx in CUE:
        if re.search(rx, q, re.I): return name
    return '其他'


def decisions(cur, prev):
    a, b = shape(cur), shape(prev)
    if a is None or b is None: return None
    return {d: a[d] == b[d] for d in DIMS}


def majority_table(mirror_dids):
    D = load_dialogues('sparc', 'train'); c = defaultdict(Counter)
    for i, d in enumerate(D):
        if i in mirror_dids: continue
        it = d['interaction']
        for j in range(1, len(it)):
            dec = decisions(it[j]['query'], it[j - 1]['query'])
            if dec is None: continue
            for dim in DIMS: c[(cue(it[j]['utterance']), dim)][dec[dim]] += 1
    return {k: (v[True] >= v[False], v[True] / (v[True] + v[False])) for k, v in c.items()}


def analyse(name, keys, META, Q, FIN, OKfin, poolok, MAJ, audit=None):
    rows = []
    for k in keys:
        if k[1] == 0 or OKfin[k]: continue
        p = (k[0], k[1] - 1)
        gd, pd = decisions(META[k]['gold'], META[p]['gold']), decisions(FIN[k], FIN[p])
        if gd is None or pd is None: continue
        bad = [d for d in DIMS if gd[d] != pd[d]]
        if not bad: continue
        rows.append(dict(k=k, bad=bad, casc=not OKfin[p], cue=cue(Q[k]), gd=gd, pd=pd, pool=poolok[k],
                         pred=all(MAJ.get((cue(Q[k]), d), (None,))[0] == gd[d] for d in bad),
                         lab=(audit or {}).get(k)))
    n = len(rows)
    print(f'\n######## {name}:答错且有继承决定错的追问轮 {n}')
    print(f'  a 级联(上一轮部署已错):{sum(r["casc"] for r in rows)}({100*sum(r["casc"] for r in rows)/n:.0f}%)')
    dirc = Counter()
    for r in rows:
        for d in r['bad']: dirc[(d, '模型保留·gold改变' if r['pd'][d] else '模型改变·gold保留')] += 1
    print('  b 方向:' + ' / '.join(f'{d}·{w} {v}' for (d, w), v in sorted(dirc.items())))
    cc = Counter(r['cue'] for r in rows)
    print('  c 问句承接类型:' + ' / '.join(f'{a} {b}' for a, b in cc.most_common()))
    np_ = [r for r in rows if not r['casc']]
    print(f'  d 非级联 {len(np_)} 轮中,gold 决定 = 同类型 train 多数决定(问句类型可预测)的:{sum(r["pred"] for r in np_)}')
    print(f'  e 池内有正解:{sum(r["pool"] for r in rows)}(非级联中 {sum(r["pool"] for r in np_)})')
    cross = Counter((('级联' if r['casc'] else '非级联'), ('池有解' if r['pool'] else '池无解')) for r in rows)
    print('  级联 × 池:' + ' / '.join(f'{a}·{b} {v}' for (a, b), v in sorted(cross.items())))
    if audit is not None:
        lc = Counter(r['lab'] or ('池有解(未审读)' if r['pool'] else '无标签') for r in rows)
        print('  f 审读标签:' + ' / '.join(f'{a} {b}' for a, b in lc.most_common()))
    return rows


def main():
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json'))
    MAJ = majority_table(set(mids))
    print('train(镜像外)同类型多数决定(保留率):')
    for c_, _ in CUE + [('其他', '')]:
        print(f'  {c_:<18} ' + ' '.join(f'{d} {100*MAJ[(c_, d)][1]:.0f}%' for d in DIMS if (c_, d) in MAJ))
    # train 镜像
    keys, META, SQL, _ = A.load('train'); _, OK, SIG, FORM = load('train')
    Dt = load_dialogues('sparc', 'train')
    Q = {k: Dt[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    FIN = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: FIN[k] = SQL[(A.NM[0], k)]; continue
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        r = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        FIN[k] = h1b(SQL[(r, k)], Q[k], True) or SQL[(r, k)]
    jobs = sorted({(FIN[k], META[k]['db']) for k in keys} | {(META[k]['gold'], META[k]['db']) for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    def ok(s, k):
        g = RAW[(META[k]['gold'], META[k]['db'])]; r = RAW.get((s, META[k]['db']))
        if r is None or g is None or canon(r) != canon(g): return False
        return canon(r, True) == canon(g, True) if 'order by' in META[k]['gold'].lower() else True
    OKfin = {k: ok(FIN[k], k) for k in keys}
    analyse('train 镜像部署式答案', keys, META, Q, FIN, OKfin, {k: any(OK[(n, k)] for n in A.NM) for k in keys}, MAJ)
    # dev
    keys, META, SQL, TSL = A.load('dev')
    from first_error import ts
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = r
    lines = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e160_A.sql', encoding='utf-8')]
    it = iter(lines); FIN = {}; Q = {}
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): FIN[(str(i), j)] = next(it); Q[(str(i), j)] = by[i][j]['question']
    with ProcessPoolExecutor(max_workers=16) as ex:
        OKfin = dict(zip(keys, ex.map(ts, [(FIN[k], META[k]['gold'], META[k]['db']) for k in keys], chunksize=8)))
    audit = {}
    for lab, txt in (('labels_noans114_v2.json', 'noans114.txt'), ('labels_noans_later.json', 'noans_later.txt')):
        idx = {}
        for l in open(f'src/experiments/e163_first_error/{txt}', encoding='utf-8'):
            m = re.match(r"##### \[(\d+)\] \('(\d+)', (\d+)\)", l)
            if m: idx[m[1]] = (m[2], int(m[3]))
        for i, v in json.load(open(f'src/experiments/e163_first_error/{lab}', encoding='utf-8')).items(): audit[idx[i]] = v['cls']
    analyse('dev 现役部署', keys, META, Q, FIN, OKfin, {k: any(TSL[(n, k)] for n in A.NM) for k in keys}, MAJ, audit)


if __name__ == '__main__':
    main()
