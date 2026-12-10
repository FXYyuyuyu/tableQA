#!/usr/bin/env python3
"""e248 用户思路 3(程式后置校验)的 J5:train 镜像池 8 链候选上的确定性矛盾规则。
每条规则:开火率(候选级)、开火时候选答错率 vs 不开火时(基率)、提升倍数;
离线模拟"校验否决 + 投票":每轮先剔除开火候选(全部开火则不剔除),再按执行签名多数票(平票取槽位靠前),对比原投票的 赢/输。
规则只用问句、本链上一轮 SQL、候选 SQL(不看 gold)。用法:check_j5.py [train|dev](dev 只在 train 定下后跑一次)"""
import json, os, re, sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e248_ops_check', 'src/experiments/e184_sync_gate', 'src/experiments/e193_baserate',
                'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sync_run as SR
import opdiff as O

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
POOL = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
        'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SPLIT]
EACH = re.compile(r'\b(each|per|every|for each|for every|respective|respectively|different|group|grouped|by|categor\w*|type|kind|all the)\b', re.I)
FILT = re.compile(r'\b(only|just|those (with|that|who|whose|which)|ones? (with|that|who|whose|which)|that (have|has|are|is|were|was)|who (have|has|are|is|were|was)|whose|where|with a|with an|with the)\b', re.I)
SORTQ = re.compile(r'\b(most|least|top|highest|lowest|largest|smallest|greatest|fewest|biggest|oldest|youngest|newest|earliest|latest|order|ordered|sort|sorted|rank|ranked|ascending|descending)\b', re.I)
HOWMANY = re.compile(r'\b(how many|number of|count)\b', re.I)


def judge(a):
    s, g, db = a
    if SPLIT == 'dev':
        from first_error import ts
        return bool(ts((s, g, db)))
    import nodistinct as N
    from transform_probe import canon
    p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def lits(sql):
    return {m.lower() for m in re.findall(r"'([^']{2,})'", (sql or '').replace('"', "'"))}


def rules(q, hist_q, prev_sql, sql):
    c = O.comp(sql); p = O.comp(prev_sql) if prev_sql else None
    if c is None: return {}
    low = (sql or '').lower(); F = {}
    F['R1 GROUP 但问句无"每个"'] = bool(c['grp']) and not EACH.search(q)
    F['R1n 新增 GROUP 但问句无"每个"'] = bool(c['grp']) and (p is None or not p['grp']) and not EACH.search(q)
    if p is not None:
        F['R2 问句有"只看"类但条件未变'] = bool(FILT.search(q)) and c['where'] == p['where'] and c['hav'] == p['hav']
    F['R3 问句有排序/最值但无 ORDER BY/MAX/MIN'] = bool(SORTQ.search(q)) and not c['order'] and not re.search(r'\b(max|min)\s*\(', low)
    F['R4 问句"how many"但无 COUNT'] = bool(HOWMANY.search(q)) and 'count(' not in low.replace(' ', '')
    F['R5 "how many"开头但 SELECT 多列'] = bool(re.match(r'\s*how many\b', q, re.I)) and len(c['sel']) > 1
    seen = ' '.join([q] + hist_q).lower() + ' ' + (prev_sql or '').lower()
    F['R6 字符串取值不在问句/历史中'] = any(v not in seen for v in lits(sql))
    if p is not None:
        cu = O.cue_op(q, hist_q[-1] if hist_q else '')
        L = O.diff(p, c); _, acc = O.op7(L)
        F['R7 规则操作类与 SQL 差分不符'] = cu is not None and L is not None and cu not in acc
    return F


def main():
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in POOL]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1]))
    jobs = [(T[c][k]['pred_sql'] or '', T[c][k]['gold'], T[c][k]['db_id']) for c in range(8) for k in keys]
    CF = f'src/experiments/e248_ops_check/ok_{SPLIT}.json'
    if os.path.exists(CF): OK = json.load(open(CF))
    else:
        with ProcessPoolExecutor(20) as ex: OK = list(ex.map(judge, jobs, chunksize=16))
        json.dump(OK, open(CF, 'w'))
    n = len(keys); ok = {(c, k): OK[c * n + q] for c in range(8) for q, k in enumerate(keys)}
    FL = {}
    for k in keys:
        hq = [T[0][(k[0], j)]['question'] for j in range(k[1])]
        for c in range(8):
            prev = T[c][(k[0], k[1] - 1)]['pred_sql'] if k[1] > 0 else None
            FL[(c, k)] = rules(T[c][k]['question'], hq, prev, T[c][k]['pred_sql'] or '')
    names = sorted({x for f in FL.values() for x in f})
    base = 1 - sum(ok.values()) / len(ok)
    print(f'== {SPLIT}:候选 {len(ok)}(8 链 × {n} 轮),候选答错基率 {100*base:.1f}%')
    sigs = {(c, k): SR.sig(T[c][k]['pred_sql'] or '', T[c][k]['db_id'], 'sparc') for c in range(8) for k in keys}

    def vote(k, alive):
        grp = {}
        for c in alive:
            if sigs[(c, k)] is not None: grp.setdefault(sigs[(c, k)], []).append(c)
        if not grp: return alive[0]
        w = max(grp, key=lambda s: (len(grp[s]), -min(grp[s])))
        return min(grp[w])
    v0 = {k: vote(k, list(range(8))) for k in keys}
    for nm in names:
        app = [(c, k) for (c, k), f in FL.items() if nm in f]
        fire = [x for x in app if FL[x][nm]]
        if not app: continue
        wf = sum(not ok[x] for x in fire) / max(len(fire), 1); wn = sum(not ok[x] for x in app if not FL[x][nm]) / max(len(app) - len(fire), 1)
        win = loss = 0
        for k in keys:
            alive = [c for c in range(8) if not FL[(c, k)].get(nm)] or list(range(8))
            v1 = vote(k, alive)
            win += ok[(v1, k)] and not ok[(v0[k], k)]; loss += ok[(v0[k], k)] and not ok[(v1, k)]
        print(f'  {nm:<30} 开火 {len(fire):>5}({100*len(fire)/len(app):.1f}%)  开火时错 {100*wf:.1f}% / 未开火 {100*wn:.1f}%(×{wf/max(wn,1e-9):.2f})'
              f'  否决投票 赢/输 {win}/{loss}')
    # 全部规则合并(任一开火即否决)
    win = loss = 0
    for k in keys:
        alive = [c for c in range(8) if not any(FL[(c, k)].values())] or list(range(8))
        v1 = vote(k, alive); win += ok[(v1, k)] and not ok[(v0[k], k)]; loss += ok[(v0[k], k)] and not ok[(v1, k)]
    print(f'  {"任一规则开火即否决":<30} 否决投票 赢/输 {win}/{loss};原投票 QM {100*sum(ok[(v0[k], k)] for k in keys)/n:.2f}')


if __name__ == '__main__':
    main()
