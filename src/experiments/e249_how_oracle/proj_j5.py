#!/usr/bin/env python3
"""e249 J5(train,零 GPU):SELECT 列表的可部署来源 = 池内 8 链的投影共识?
投影 = 顶层 SELECT 项的规范形集合(去表限定、小写、去 DISTINCT、顺序无关;集合运算取左支)。
1 各链投影与 gold 投影一致率;池多数投影(按投影签名计票,平票取槽位靠前)的一致率;按多数票数分层。
2 池投票答错的轮:投票答案投影是否 = gold;多数投影是否 = gold;是否有链投影 = gold。
3 分层投票模拟:先取多数投影,再在该投影的候选里按执行签名多数 → 对原投票 赢/输(官方语义)。
4 若把多数投影作为提示给"投影与多数不同"的链重生成,能修的上限:这些链在多数投影 = gold 的轮里的个数。
用法:proj_j5.py train|dev"""
import json, os, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e248_ops_check']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sqlglot
from sqlglot import exp
import sync_run as SR
import opdiff as O

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
POOL = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
        'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SPLIT]
OKF = {'train': 'src/experiments/e248_ops_check/ok_train.json', 'dev': 'src/experiments/e248_ops_check/ok_dev.json'}[SPLIT]


def proj(sql):
    try: t = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
    except Exception: return None
    if t is None: return None
    top = t if isinstance(t, exp.Select) else next(t.find_all(exp.Select), None)
    if top is None: return None
    out = []
    for e in top.expressions:
        e = e.this if isinstance(e, exp.Alias) else e
        e = e.copy()
        for d in e.find_all(exp.Distinct):
            if d.expressions and d.parent is not None and len(d.expressions) == 1: d.replace(d.expressions[0])
        if isinstance(e, exp.Column) and isinstance(e.this, exp.Star): out.append('*'); continue
        out.append(O._norm(e))
    return frozenset(out)


def main():
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{r}/traces.jsonl'))} for r in POOL]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1])); n = len(keys)
    OK = json.load(open(OKF)); ok = {(c, k): OK[c * n + q] for c in range(8) for q, k in enumerate(keys)}
    GP = {k: proj(T[0][k]['gold']) for k in keys}
    P = {(c, k): proj(T[c][k]['pred_sql']) for c in range(8) for k in keys}
    S = {(c, k): SR.sig(T[c][k]['pred_sql'] or '', T[c][k]['db_id'], 'sparc') for c in range(8) for k in keys}

    def maj(items):
        grp = {}
        for c, v in items:
            if v is not None: grp.setdefault(v, []).append(c)
        if not grp: return None, [], 0
        w = max(grp, key=lambda x: (len(grp[x]), -min(grp[x])))
        return w, grp[w], len(grp[w])
    st = Counter(); byv = Counter(); byv_ok = Counter(); win = loss = 0; regen = Counter()
    for k in keys:
        fo = 'all'
        _, wc, _ = maj([(c, S[(c, k)]) for c in range(8)]); v0 = min(wc) if wc else 0
        mp, mc, mv = maj([(c, P[(c, k)]) for c in range(8)])
        byv[mv] += 1; byv_ok[mv] += mp == GP[k]
        for c in range(8): st[f'链{c}投影对'] += P[(c, k)] == GP[k]
        st['多数投影对'] += mp == GP[k]
        if not ok[(v0, k)]:
            st['池错'] += 1; st['池错_投票答案投影对'] += P[(v0, k)] == GP[k]; st['池错_多数投影对'] += mp == GP[k]
            st['池错_有链投影对'] += any(P[(c, k)] == GP[k] for c in range(8))
        # 分层投票:多数投影内按执行签名多数
        _, wc2, _ = maj([(c, S[(c, k)]) for c in mc]) if mc else (None, [], 0)
        v1 = min(wc2) if wc2 else v0
        win += ok[(v1, k)] and not ok[(v0, k)]; loss += ok[(v0, k)] and not ok[(v1, k)]
        # 重生成上限:多数投影 = gold 且 ≥5 票时,投影不同于多数的链
        if mp == GP[k] and mv >= 5:
            regen['可修链次'] += sum(P[(c, k)] != mp for c in range(8)); regen['其中池已对'] += (not ok[(v0, k)]) == False and sum(P[(c, k)] != mp for c in range(8))
            regen['池错且多数投影对'] += not ok[(v0, k)]
        if mp != GP[k] and mv >= 5: regen['强多数投影错(会误导)'] += sum(P[(c, k)] != mp for c in range(8))
    print(f'== {SPLIT}:{n} 轮。各链投影 = gold:' + ' '.join(f'{POOL[c][:10]} {100*st[f"链{c}投影对"]/n:.1f}' for c in range(8)))
    print(f'   池多数投影 = gold {100*st["多数投影对"]/n:.1f}%;按多数票数:' + ', '.join(f'{v}票 {byv[v]} 轮 对 {100*byv_ok[v]/max(byv[v],1):.0f}%' for v in sorted(byv)))
    print(f'   池投票答错 {st["池错"]} 轮:投票答案投影已对 {st["池错_投票答案投影对"]};多数投影对 {st["池错_多数投影对"]};有链投影对 {st["池错_有链投影对"]}')
    print(f'   分层投票(先多数投影、再执行多数):赢/输 {win}/{loss}')
    print(f'   多数投影 ≥5 票且 = gold 的轮里,投影与多数不同的链次 {regen["可修链次"]}(池错的这种轮 {regen["池错且多数投影对"]});'
          f' ≥5 票但多数投影错时会被误导的链次 {regen["强多数投影错(会误导)"]}')


if __name__ == '__main__':
    main()
