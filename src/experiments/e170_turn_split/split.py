#!/usr/bin/env python3
"""e170:按"首轮 / 追问轮"拆分已有机制与错误(零 GPU)。
A 错误构成(dev 328 错轮):池有正解 / M / E / C / A / G,按轮类型。
B 答案形状、问句取值(e057 宿主)单链与替换入池的赢/输,按轮类型(train;dev 仅形状)。
C H1b(dev 部署)与 DPC 跨簇对决(e169)赢/输,按轮类型。
D H7"无方向词时 DESC→升序":train 全量 gold 基率 + train 镜像部署式答案 + dev 部署,按轮类型。
E DPC 诊断:挑战者对而未改判时,求解器答案更像哪一侧。"""
import json, os, sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e164_flip_band',
                'src/experiments/e158_calibration_hints', 'src/experiments/e147_train_mirror']
import anatomy as A
import flip_band as F
from h7_order import state, to_asc, ts
from h1_rule import rewrite as h1b
from transform_probe import canon, run
from mtsql.data.loader import load_dialogues

T = lambda k: '首轮' if int(k[1]) == 0 else '追问'


def part_A():
    fx = json.load(open('src/experiments/e163_first_error/fixability.json'))
    keys, _, _, _ = A.load('dev')
    n = Counter(T(k) for k in keys)
    c = defaultdict(Counter)
    for k in fx['has']: c[T(k)]['池有正解'] += 1
    for kk, cls in fx['no'].items(): c[T(kk.split('|'))][cls] += 1
    print('## A dev 错轮构成(占该类轮数的 pp)')
    for t in ('首轮', '追问'):
        tot = sum(c[t].values())
        print(f'  {t} {n[t]} 轮,错 {tot}({100*tot/n[t]:.1f}%):' + ' / '.join(f'{x} {c[t][x]}({100*c[t][x]/n[t]:.1f})' for x in ('池有正解', 'M', 'E', 'C', 'A', 'G')))


def part_B():
    F.VARIANTS = {'e057+形状': ('e160_shape', 'e057首轮池', 'e160d_shape'), 'e057+取值': ('e160_vh', 'e057首轮池', None)}
    for split in ('train', 'dev'):
        if split == 'train': keys, OK, SIG, FORM = F.load_train(); avail = F.VARIANTS
        else: keys, OK, SIG, FORM, avail = F.load_dev()
        base = {k: F.vote(A.NM, k, OK, SIG, FORM) for k in keys}
        print(f'## B {split}')
        for v, (_, host, _) in avail.items():
            pool = [v if n == host else n for n in A.NM]
            nv = {k: F.vote(pool, k, OK, SIG, FORM) for k in keys}
            for t in ('首轮', '追问'):
                ks = [k for k in keys if T(k) == t]
                h = sum(OK[(host, k)] for k in ks); x = sum(OK[(v, k)] for k in ks)
                w = sum(nv[k] and not base[k] for k in ks); l = sum(base[k] and not nv[k] for k in ks)
                print(f'  {v:<10}{t}  单链 {100*h/len(ks):.2f} → {100*x/len(ks):.2f}({100*(x-h)/len(ks):+.2f})  替换入池 赢 {w} / 输 {l}')


def part_C():
    Rc = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    by = defaultdict(dict)
    for r in Rc: by[int(r['dialog_id'])][r['turn_id']] = None
    lines = [l.rstrip('\n') for l in open('src/experiments/e160_shape_values/out/pred_e160_A.sql', encoding='utf-8')]
    it = iter(lines); pred = []
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): pred.append(next(it))
    ch = [q for q, (s, r) in enumerate(zip(pred, Rc)) if (h1b(s, r['question'], True) or s) != s]
    pre = {}
    # H1b 已在 pred 里;看 H1b 改动过的轮:用 e160 A(已含 H1b)无法复原,改用 H1b 在"去 H1b"上的影响统计已记于 e158,此处只报 DPC
    print('## C DPC 跨簇对决(e169)按轮类型 赢/输')
    for sp in ('train', 'dev'):
        E = json.load(open(f'src/experiments/e169_dpc/eval_{sp}.json'))
        c = defaultdict(Counter)
        for r in E:
            if r['la'] is None: continue
            t = T(r['key']); c[(r['kind'], t)]['赢'] += bool(r['switch'] and r['lb'] and not r['la']); c[(r['kind'], t)]['输'] += bool(r['switch'] and r['la'] and not r['lb'])
        print(f'  {sp}: ' + ' | '.join(f'{k[0]}·{k[1]} {v["赢"]}/{v["输"]}' for k, v in sorted(c.items())))
    return pred, Rc


def part_D(pred, Rc):
    print('## D H7 无方向词时 DESC→升序')
    D = load_dialogues('sparc', 'train'); c = defaultdict(Counter)
    for d in D:
        for j, t in enumerate(d['interaction']):
            v = state(t['query'], t['utterance'])
            if v is not None: c['首轮' if j == 0 else '追问'][v] += 1
    for t in ('首轮', '追问'):
        n = c[t][True] + c[t][False]
        print(f'  train 全量 gold {t}:适用 {n},升序 {100*c[t][True]/max(n,1):.1f}%')
    # dev 部署
    cand = [q for q, (s, r) in enumerate(zip(pred, Rc)) if state(s, r['question']) is False]
    with ProcessPoolExecutor(max_workers=16) as ex:
        a = list(ex.map(ts, [(pred[q], Rc[q]['gold'], Rc[q]['db_id']) for q in cand]))
        b = list(ex.map(ts, [(to_asc(pred[q]), Rc[q]['gold'], Rc[q]['db_id']) for q in cand]))
    cc = defaultdict(Counter)
    for q, x, y in zip(cand, a, b):
        t = '首轮' if Rc[q]['turn_id'] == 0 else '追问'; cc[t]['n'] += 1; cc[t]['对'] += y > x; cc[t]['错'] += y < x
    print('  dev 部署:' + ' | '.join(f'{t} 适用且 DESC {v["n"]},改对 {v["对"]} / 改错 {v["错"]}' for t, v in cc.items()))
    # train 镜像部署式答案(简化数票 + H1b)
    keys, META, SQL, _ = A.load('train')
    mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); Dt = D
    Q = {k: Dt[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
    from blocs import load
    _, OK, SIG, FORM = load('train')
    FIN = {}
    for k in keys:
        g = defaultdict(list)
        for n in A.NM:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: continue
        best = max(g, key=lambda s: (len(g[s]), -min(A.NM.index(n) for n in g[s])))
        r = max(g[best], key=lambda n: (FORM[(n, k)], -A.NM.index(n)))
        FIN[k] = h1b(SQL[(r, k)], Q[k], True) or SQL[(r, k)]
    cand = [k for k in FIN if state(FIN[k], Q[k]) is False]
    jobs = sorted({(FIN[k], META[k]['db']) for k in cand} | {(to_asc(FIN[k]), META[k]['db']) for k in cand} | {(META[k]['gold'], META[k]['db']) for k in cand})
    with ProcessPoolExecutor(max_workers=16) as ex: RAW = dict(ex.map(run, jobs, chunksize=8))
    def ok(s, k):
        g = RAW[(META[k]['gold'], META[k]['db'])]; r = RAW.get((s, META[k]['db']))
        if r is None or g is None or canon(r) != canon(g): return False
        return canon(r, True) == canon(g, True) if 'order by' in META[k]['gold'].lower() else True
    cc = defaultdict(Counter)
    for k in cand:
        x, y = ok(FIN[k], k), ok(to_asc(FIN[k]), k); t = T(k)
        cc[t]['n'] += 1; cc[t]['对'] += y and not x; cc[t]['错'] += x and not y
    print('  train 镜像部署式:' + ' | '.join(f'{t} 适用且 DESC {v["n"]},改对 {v["对"]} / 改错 {v["错"]}' for t, v in cc.items()))


def part_E():
    print('## E DPC:挑战者 B 对的对决里,求解器的 BS-F1 情况')
    for sp in ('train', 'dev'):
        E = json.load(open(f'src/experiments/e169_dpc/eval_{sp}.json'))
        R = [r for r in E if r['kind'] == 'X' and r['lb'] and not r['la']]
        c = Counter()
        for r in R:
            if r['status'] != 'ok': c['求解器执行失败'] += 1
            elif r['switch']: c['改判(认出)'] += 1
            elif r['fa'] == r['fb']: c['两侧同分(没分开)'] += 1
            elif r['fa'] >= 0.999: c['求解器答案=擂主(同一误读)'] += 1
            else: c['更像擂主但不完全相同'] += 1
        print(f'  {sp} B 对 {len(R)}:' + ' / '.join(f'{a} {b}' for a, b in c.most_common()))


if __name__ == '__main__':
    part_A(); part_B(); pred, Rc = part_C(); part_D(pred, Rc); part_E()
