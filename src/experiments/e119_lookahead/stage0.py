#!/usr/bin/env python3
"""e119 阶段 0(零模型):历史错了,下一轮的生成会不会"看起来不健康"?

候选都是各路线按自己的历史生成的,无法直接模拟"换历史",故测离线代理:
用**不依赖 gold 的本轮健康度特征**预测"上一轮是否正确",看 AUC 够不够。

两类特征必须分开(否则会自欺):
- **前瞻特征**:只用"下一轮"(即当前轮)的信息 —— 这才是机制要用的信号。
- **上一轮自身特征**(污染项):上一轮的票数边际 / 结果形态 —— 用它预测上一轮对错是同义反复
  (票数边际与正确率相关是已知事实:触发轮数票只对 38–39%),**不计入门**。

决定性口径:部署只在**票数不可信轮**触发,所以 AUC 必须在该子集内仍然成立(同 e103 的条件 AUC 纪律)。
数据:SParC train,5 路 8B 候选(与 dev 数据库不相交);正确性 = 原库执行结果与 gold 一致(train 无 test-suite 库)。
**预注册门:触发子集内、仅用前瞻特征(单特征或两特征秩和)的 AUC ≥ 0.65。**
"""
import hashlib, json, os, pickle, re, sqlite3, sys, time
import numpy as np
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(EXP, 'e111_judge_accuracy'), os.path.join(EXP, 'e105_vote_refine')]
import instgen as G
from mtsql.data.loader import load_dialogues

TRUNS = ['e024_train_mining', 'e038a_train_e008a', 'e038b_train_e020', 'e038c_train_e005', 'e031_e014_train']
GATE = 0.65
EXPKL = os.path.join(HERE, 'ex_cache.pkl')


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
    return key, dict(sig=sig, lab=(len(cols), h), n_rows=len(rows), n_cols=len(cols))


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float)
    if y.all() or not y.any():
        return float('nan')
    order = np.argsort(s, kind='mergesort'); sv = s[order]
    r = np.empty(len(s), float); i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def rank(v):
    v = np.asarray(v, float)
    o = np.argsort(v, kind='mergesort')
    r = np.empty(len(v)); r[o] = np.arange(len(v))
    return r / max(len(v) - 1, 1)


def table_of(sql):
    return {t.lower() for t in re.findall(r'(?:from|join)\s+([a-z_][a-z0-9_]*)', sql or '', re.I)}


def report(title, feats, y, kinds, mask=None):
    m = np.ones(len(y), bool) if mask is None else np.asarray(mask, bool)
    yy = np.asarray(y, bool)[m]
    print(f'\n【{title}】n={int(m.sum())},其中"上一轮正确"{100 * yy.mean():.1f}%')
    if yy.all() or not yy.any():
        return {}, None
    out = {}
    for k, v in feats.items():
        vv = np.asarray(v, float)[m]
        if len(set(vv)) > 1:
            out[k] = auc(yy, vv)
    for k, a in sorted(out.items(), key=lambda kv: -abs(kv[1] - 0.5)):
        print(f'  {"〔前瞻〕" if kinds[k] == "look" else "〔上一轮·污染〕"}{k:<28} AUC {a:.3f}'
              f'  {"高分↔上一轮对" if a > 0.5 else "高分↔上一轮错"}')
    look = [k for k in out if kinds[k] == 'look']
    best_pair = None
    for i in range(len(look)):
        for j in range(i + 1, len(look)):
            a, b = look[i], look[j]
            sa = rank(np.asarray(feats[a], float)[m]) * (1 if out[a] > 0.5 else -1)
            sb = rank(np.asarray(feats[b], float)[m]) * (1 if out[b] > 0.5 else -1)
            v = auc(yy, sa + sb)
            if best_pair is None or v > best_pair[0]:
                best_pair = (v, a, b)
    if best_pair:
        print(f'  最佳两前瞻特征秩和:{best_pair[1]} + {best_pair[2]} ⇒ AUC {best_pair[0]:.3f}')
    return out, best_pair


if __name__ == '__main__':
    D = load_dialogues('sparc', 'train')
    cand = defaultdict(dict)
    for rn in TRUNS:
        for l in open(os.path.join(G.ROOT, 'src', 'runs', rn, 'traces.jsonl'), encoding='utf-8'):
            t = json.loads(l)
            cand[(int(t['dialog_id']), int(t['turn_id']))][rn] = t['pred_sql'] or ''
    keys = sorted(k for k, v in cand.items() if len(v) == len(TRUNS))
    if os.path.exists(EXPKL):
        EX = pickle.load(open(EXPKL, 'rb'))
        print(f'复用执行缓存 {EXPKL}({len(EX)} 条)', flush=True)
    else:
        jobs = [((di, j, 'gold'), D[di]['interaction'][j]['query'], D[di]['database_id']) for di, j in keys]
        jobs += [((di, j, rn), cand[(di, j)][rn], D[di]['database_id']) for di, j in keys for rn in TRUNS]
        print(f'train 轮次 {len(keys)},执行 {len(jobs)} 条 SQL…', flush=True)
        with ProcessPoolExecutor(max_workers=16) as ex:
            EX = dict(ex.map(run, jobs, chunksize=64))
        pickle.dump(EX, open(EXPKL, 'wb'))

    ok = lambda di, j, rn: bool(EX[(di, j, rn)] and EX[(di, j, 'gold')] and EX[(di, j, rn)]['lab'] == EX[(di, j, 'gold')]['lab'])
    vote = {}
    for di, j in keys:
        g = defaultdict(list)
        for i, rn in enumerate(TRUNS):
            if EX[(di, j, rn)] is not None:
                g[EX[(di, j, rn)]['sig']].append(i)
        if not g:
            continue
        best = max(g, key=lambda s: (len(g[s]), -min(g[s])))
        n_exec = sum(len(m) for m in g.values())
        vote[(di, j)] = dict(rn=TRUNS[min(g[best])], win=len(g[best]), n_exec=n_exec, n_clu=len(g),
                             ok=ok(di, j, TRUNS[min(g[best])]),
                             empty=sum(1 for rn in TRUNS if EX[(di, j, rn)] and EX[(di, j, rn)]['sig'][0] == 'EMPTY'),
                             trig=len(g[best]) <= n_exec / 2)

    # ---------------- 逐路线口径(条件干净):特征 = 本轮健康度,目标 = 该路线自己上一轮是否正确
    rf, kr, y_route, trig_route = defaultdict(list), {}, [], []
    for di, j in keys:
        if (di, j - 1) not in vote:
            continue
        for rn in TRUNS:
            e, ep = EX[(di, j, rn)], EX[(di, j - 1, rn)]
            if e is None or ep is None:
                continue
            same = sum(1 for o in TRUNS if EX[(di, j, o)] is not None and EX[(di, j, o)]['sig'] == e['sig'])
            tp, tc = table_of(cand[(di, j - 1)][rn]), table_of(cand[(di, j)][rn])
            y_route.append(ok(di, j - 1, rn)); trig_route.append(vote[(di, j - 1)]['trig'])
            rf['本轮与池内同签名数'].append(float(same)); kr['本轮与池内同签名数'] = 'look'
            rf['本轮非空结果'].append(0.0 if e['sig'][0] == 'EMPTY' else 1.0); kr['本轮非空结果'] = 'look'
            rf['本轮行数(对数)'].append(np.log1p(e['n_rows'])); kr['本轮行数(对数)'] = 'look'
            rf['本轮 SQL 长度(对数)'].append(np.log1p(len(cand[(di, j)][rn]))); kr['本轮 SQL 长度(对数)'] = 'look'
            rf['本轮表 ⊆ 上一轮表'].append(float(bool(tc) and tc <= tp)); kr['本轮表 ⊆ 上一轮表'] = 'look'
            rf['与上一轮表 Jaccard'].append(len(tc & tp) / max(len(tc | tp), 1)); kr['与上一轮表 Jaccard'] = 'look'
            rf['上一轮非空结果'].append(0.0 if ep['sig'][0] == 'EMPTY' else 1.0); kr['上一轮非空结果'] = 'prev'
            rf['上一轮行数(对数)'].append(np.log1p(ep['n_rows'])); kr['上一轮行数(对数)'] = 'prev'

    # ---------------- 池口径(贴合部署):特征 = 本轮池级一致度,目标 = 上一轮数票是否正确
    pf, kp, y_pool, trig_pool = defaultdict(list), {}, [], []
    for di, j in keys:
        if (di, j) not in vote or (di, j - 1) not in vote:
            continue
        v, vp = vote[(di, j)], vote[(di, j - 1)]
        tp, tc = table_of(cand[(di, j - 1)][vp['rn']]), table_of(cand[(di, j)][v['rn']])
        y_pool.append(vp['ok']); trig_pool.append(vp['trig'])
        pf['本轮胜出簇占比'].append(v['win'] / max(v['n_exec'], 1)); kp['本轮胜出簇占比'] = 'look'
        pf['本轮簇数(取负)'].append(-float(v['n_clu'])); kp['本轮簇数(取负)'] = 'look'
        pf['本轮可执行候选数'].append(float(v['n_exec'])); kp['本轮可执行候选数'] = 'look'
        pf['本轮空结果候选数(取负)'].append(-float(v['empty'])); kp['本轮空结果候选数(取负)'] = 'look'
        pf['本轮胜出为非空'].append(float(EX[(di, j, v['rn'])]['sig'][0] != 'EMPTY')); kp['本轮胜出为非空'] = 'look'
        pf['胜出表 ⊆ 上一轮表'].append(float(bool(tc) and tc <= tp)); kp['胜出表 ⊆ 上一轮表'] = 'look'
        pf['与上一轮表 Jaccard'].append(len(tc & tp) / max(len(tc | tp), 1)); kp['与上一轮表 Jaccard'] = 'look'
        pf['上一轮胜出簇占比'].append(vp['win'] / max(vp['n_exec'], 1)); kp['上一轮胜出簇占比'] = 'prev'
        pf['上一轮胜出为非空'].append(float(EX[(di, j - 1, vp['rn'])]['sig'][0] != 'EMPTY')); kp['上一轮胜出为非空'] = 'prev'

    print(f'\n样本:逐路线 {len(y_route)} | 池 {len(y_pool)}(触发子集 {int(np.sum(trig_pool))})')
    r_all, r_pair = report('逐路线 · 全部轮', rf, y_route, kr)
    r_tr, r_pair_tr = report('逐路线 · 仅触发子集(上一轮胜出簇未过半)', rf, y_route, kr, trig_route)
    p_all, p_pair = report('池 · 全部轮', pf, y_pool, kp)
    p_tr, p_pair_tr = report('池 · 仅触发子集(决定性口径)', pf, y_pool, kp, trig_pool)

    nxt = lambda cond: np.mean([vote[(di, j)]['ok'] for di, j in keys
                                if (di, j) in vote and (di, j - 1) in vote and cond(vote[(di, j - 1)])])
    print(f'\ntrain 池级级联:P(本轮对|上一轮对) {100 * nxt(lambda v: v["ok"]):.1f}% vs '
          f'P(本轮对|上一轮错) {100 * nxt(lambda v: not v["ok"]):.1f}%')

    cands_gate = [a for k, a in p_tr.items() if kp[k] == 'look'] + ([p_pair_tr[0]] if p_pair_tr else [])
    best = max((max(a, 1 - a) for a in cands_gate if not np.isnan(a)), default=float('nan'))
    print(f'\n【预注册门】触发子集内、仅前瞻特征的最佳 AUC = {best:.3f} vs 门 {GATE} ⇒ '
          f'**{"进入阶段 1" if best >= GATE else "停,不上 GPU"}**')
    json.dump(dict(route_all=r_all, route_trig=r_tr, pool_all=p_all, pool_trig=p_tr,
                   pool_trig_pair=p_pair_tr, gate=GATE, best_lookahead_trig=best, pass_=bool(best >= GATE)),
              open(os.path.join(HERE, 'stage0.json'), 'w'), ensure_ascii=False, indent=1,
              default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    print('写出', os.path.join(HERE, 'stage0.json'))
