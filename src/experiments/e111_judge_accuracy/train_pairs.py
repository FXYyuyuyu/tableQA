#!/usr/bin/env python3
"""e111 训练集开发集(零模型):5 路 8B train 候选 → 票数不可靠的 X 团间成对 → 生成器 v2 区分实例。

- 候选:e110 标定用的 5 路 8B train 候选(各 2771 轮,dialog_id = 加载器列表下标)。train 与 dev 数据库不相交。
- 正确性:原库执行结果与 gold 一致(列数 + 排序后行集;train 无 test-suite 库)。
- 选择规则与 dev 同构:执行签名聚类(非空 = 行集哈希 + 列数;空 = 列名)→ 最大簇(平局取位置靠前)→ 簇内取位置靠前的成员。
- 票数不可靠 = 至少两个簇,且胜出簇 ≤ 可执行候选数的一半;成对 = 胜出簇代表 vs 第二大簇代表;只保留对错不同的成对。
- 抽样:找到区分实例的成对里按固定种子抽 SAMPLE_N 对做判官变体筛选;其余作为少样本示例池。
gold 只用于正确性标签、忠实度测量和示例标签,不进入被判样本的提示。
"""
import hashlib, json, os, random, sqlite3, sys, time
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(EXP, 'e105_vote_refine'), os.path.join(EXP, 'e107_distinguish'), HERE]
import instgen as G
from diagnose import feats, diff_dims
from mtsql.data.loader import load_dialogues

TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020', 'e038c_train_e005', 'e031_e014_train']
SAMPLE_N, SEED = 160, 0


def run(args):
    key, sql, db = args
    try:
        con = sqlite3.connect(f'file:{G.db_path(db)}?mode=ro', uri=True)
        con.text_factory = lambda b: b.decode(errors='ignore')
        t0 = time.time()
        con.set_progress_handler(lambda: 1 if time.time() - t0 > 8 else 0, 20000)
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [tuple('' if v is None else str(v) for v in r) for r in cur.fetchmany(20000)]
        con.close()
    except Exception:
        return key, None
    h = hashlib.sha1(repr(tuple(sorted(rows))).encode('utf-8')).hexdigest()[:16]
    sig = ('ROWS', h, len(cols)) if rows else ('EMPTY', tuple(str(c).lower() for c in cols))
    return key, dict(sig=sig, lab=(len(cols), h), cols=cols)


def work(task):
    res = G.search(task['db'], task['sql_w'], task['sql_r'], dcols=task['dcols'], tables=task['tables'] or None,
                   seed=task['seed'])
    out = {k: v for k, v in task.items() if k != 'gold'}
    out['ok'] = res['ok']
    if not res['ok']:
        out['why'] = res['why']
        return out
    sw, sr, sg = (G.exec_on_instance(res, s) for s in (task['sql_w'], task['sql_r'], task['gold']))
    out.update(inst=res['inst'], view_w=res['view_a'], view_r=res['view_b'], view_g=G.view_on_instance(res, task['gold']),
               rows=res['rows'], one_empty=res['one_empty'], fk=res['fk'], nulls=res['nulls'], n_found=res['n_found'],
               secs=res['secs'], r_eq_gold=bool(sg is not None and sg == sr), w_eq_gold=bool(sg is not None and sg == sw))
    out['reliable'] = out['one_empty'] and out['rows'] <= 2 and not ({'投影差异', '聚合/分组差异'} & set(out['dims']))
    return out


if __name__ == '__main__':
    D = load_dialogues('sparc', 'train')
    cand = defaultdict(dict)
    for rn in TRUNS:
        for l in open(os.path.join(G.ROOT, 'src', 'runs', rn, 'traces.jsonl'), encoding='utf-8'):
            t = json.loads(l)
            di, j = int(t['dialog_id']), int(t['turn_id'])
            assert D[di]['interaction'][j]['utterance'].strip() == t['question'].strip()
            cand[(di, j)][rn] = t['pred_sql'] or ''
    keys = sorted(k for k, v in cand.items() if len(v) == len(TRUNS))
    jobs = [((di, j, 'gold'), D[di]['interaction'][j]['query'], D[di]['database_id']) for di, j in keys]
    jobs += [((di, j, rn), cand[(di, j)][rn], D[di]['database_id']) for di, j in keys for rn in TRUNS]
    print(f'train 轮次 {len(keys)},执行 {len(jobs)} 条 SQL…', flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        EX = dict(ex.map(run, jobs, chunksize=64))

    ok = lambda di, j, rn: bool(EX[(di, j, rn)] and EX[(di, j, 'gold')] and EX[(di, j, rn)]['lab'] == EX[(di, j, 'gold')]['lab'])
    picked = {}
    for di, j in keys:
        g = defaultdict(list)
        for i, rn in enumerate(TRUNS):
            if EX[(di, j, rn)] is not None:
                g[EX[(di, j, rn)]['sig']].append(i)
        if g:
            best = max(g, key=lambda s: (len(g[s]), -min(g[s])))
            picked[(di, j)] = (g, best, sum(len(m) for m in g.values()))
    vote_ok = np.mean([ok(di, j, TRUNS[min(picked[(di, j)][0][picked[(di, j)][1]])]) for di, j in keys if (di, j) in picked])
    oracle = np.mean([any(ok(di, j, rn) for rn in TRUNS) for di, j in keys])
    print(f'5 路数票(原库口径){100 * vote_ok:.2f} | 5 路 oracle {100 * oracle:.2f}')

    tasks, weak = [], 0
    for di, j in keys:
        if (di, j) not in picked:
            continue
        g, best, n_exec = picked[(di, j)]
        if len(g) < 2:
            continue
        share = len(g[best]) / n_exec
        weak += share <= 0.5
        second = sorted((s for s in g if s != best), key=lambda s: (-len(g[s]), min(g[s])))[0]
        w, r = TRUNS[min(g[best])], TRUNS[min(g[second])]
        tw, tr = ok(di, j, w), ok(di, j, r)
        if tw == tr:
            continue
        fp = None
        if (di, j - 1) in picked:
            gp, bp, _ = picked[(di, j - 1)]
            fp = feats(cand[(di, j - 1)][TRUNS[min(gp[bp])]])
        fw, fr = feats(cand[(di, j)][w]), feats(cand[(di, j)][r])
        dims, dcols = diff_dims(fw, fr, fp)
        it = D[di]['interaction']
        tasks.append(dict(key=f'{di}-{j}', di=di, j=j, db=D[di]['database_id'], w=w, r=r, sql_w=cand[(di, j)][w],
                          sql_r=cand[(di, j)][r], gold=it[j]['query'], votes=len(g[best]), n_exec=n_exec, share=share, dims=dims,
                          dcols=sorted(dcols), tables=sorted(set(fw['tables'] if fw else ()) | set(fr['tables'] if fr else ())),
                          history=[x['utterance'] for x in it[:j]], question=it[j]['utterance'], tw=tw, tr=tr,
                          seed=di * 100 + j))
    print(f'票数不可靠轮 {weak} | 全部票数下对错不同的 X 团间成对 {len(tasks)}(异议方对 {sum(x["tr"] for x in tasks)} / 数票对 {sum(x["tw"] for x in tasks)})', flush=True)
    with ProcessPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(work, tasks, chunksize=2))
    fd = [x for x in res if x['ok']]
    faith = [x for x in fd if (x['tr'] and x['r_eq_gold'] and not x['w_eq_gold']) or (x['tw'] and x['w_eq_gold'] and not x['r_eq_gold'])]
    print(f'找到区分实例 {len(fd)}/{len(res)} | 一侧为空 {sum(x["one_empty"] for x in fd)} / ≤2 行 {sum(x["rows"] <= 2 for x in fd)} / '
          f'可靠形态 {sum(x["reliable"] for x in fd)}(异议方对 {sum(x["reliable"] and x["tr"] for x in fd)})'
          f' | 忠实 {len(faith)}/{len(fd)} | 未找到原因 {dict(Counter(x["why"] for x in res if not x["ok"]))}')
    print('分歧维度:', dict(Counter(d for x in fd for d in x['dims']).most_common()))
    for name, f in (('胜出簇 ≤ 一半', lambda x: x['share'] <= 0.5), ('一半 < 胜出簇 ≤ 60%', lambda x: 0.5 < x['share'] <= 0.6),
                    ('胜出簇 > 60%(示例池)', lambda x: x['share'] > 0.6)):
        rr = [x for x in fd if f(x)]
        print(f'  {name}:找到实例 {len(rr)}(异议方对 {sum(x["tr"] for x in rr)} / 数票对 {sum(x["tw"] for x in rr)} / 可靠形态 {sum(x["reliable"] for x in rr)})')
    rng = random.Random(SEED)
    elig = sorted((x for x in fd if x['share'] <= 0.6), key=lambda x: x['key'])
    sample = set(x['key'] for x in rng.sample(elig, min(SAMPLE_N, len(elig))))
    with open(os.path.join(HERE, 'pairs_train.jsonl'), 'w', encoding='utf-8') as f:
        for x in fd:
            x['sample'] = x['key'] in sample
            f.write(json.dumps(x, ensure_ascii=False) + '\n')
    S = [x for x in fd if x['sample']]
    print(f'抽样 {len(S)} 对:异议方对 {sum(x["tr"] for x in S)} / 数票对 {sum(x["tw"] for x in S)} | 可靠形态 {sum(x["reliable"] for x in S)}'
          f' | 示例池 {len(fd) - len(S)} 对')
    print('写出', os.path.join(HERE, 'pairs_train.jsonl'))
