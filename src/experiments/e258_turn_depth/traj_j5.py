#!/usr/bin/env python3
"""e258 用户第 2 点:轨迹一致性作为选择约束(确定性)。上一轮"选中 SQL"= 池上一轮简化多数票答案。
 R-F 过滤保持:候选删掉了上一轮选中 SQL 的某个顶层 WHERE 合取项,而追问无放宽词、也无新实体 → 可疑
 R-T 主表保持:候选的 FROM 不再包含上一轮选中 SQL 的主表(首个 FROM 表),而追问里没有属于候选新表的实体词 → 可疑
 R-O 排序继承:上一轮选中 SQL 有 ORDER BY / LIMIT,候选去掉了,而追问无放宽词 → 可疑
J5:① gold 自身(上一轮 gold → 本轮 gold)被判可疑的比例 = 正确答案被误杀的基率;② 候选级:被标记候选答错率 vs 基率;
③ 池级:剔除被标记候选(全被标记则不动)/ 被标记候选按 0.5 票计 → 对原投票 赢/输。用法:traj_j5.py train|dev"""
import json, os, re, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate', 'src/experiments/e248_ops_check', 'src/experiments/e193_baserate',
                'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
import sync_run as SR, opdiff as O

SPLIT = sys.argv[1] if len(sys.argv) > 1 else 'train'
CH = {'train': ['e216_e055fp_firstA', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow', 'e147_e005', 'e179_opfirst_a7', 'e147_chainrw_v2', 'e147_compedit'],
      'dev': ['e215d_e055fp_lessonfirst', 'e139_plan2', 'e139_edit', 'e224d_e170_fix', 'e139_e005', 'e179d_opfirst_a7', 'e142_chainrw_bankv2', 'e224d_compedit_fix']}[SPLIT]
TAG = {'train': 'e247t5', 'dev': 'e241'}[SPLIT]
OKF = {'train': 'src/experiments/e248_ops_check/ok_train.json', 'dev': 'src/experiments/e247_consensus_core/im_gap_ok.json'}[SPLIT]
RELAX = re.compile(r"\b(all|every|any|each|whole|entire|total|overall|everything|everyone|regardless|instead|change|replace|remove|without|ignore|other|others|rest|also|too|or|either|both|in general|altogether|including|only)\b", re.I)
TB = {t['db_id']: t for t in json.load(open('data/sparc/tables.json'))}
STOP = set('the a an of in on for to and or is are was were be by with what which who how many much show list find give me tell all their its it this that these those them they do does did please can you could i we also only just about there have has had from at as than more less most least each per name names number'.split())


def sing(w): return w[:-3] + 'y' if w.endswith('ies') else (w[:-1] if w.endswith('s') and len(w) > 3 else w)


def words(s): return {sing(w) for w in re.findall(r'[a-z]+', (s or '').lower().replace('_', ' ')) if w not in STOP and len(w) > 2}


def new_entity(q, hist_qs, db, tabs_new):
    """问句里有、此前问句里没有的:引号串 / 数字 / 大写词 / 新表(及其列)的名称词。"""
    prev = set().union(*[words(x) for x in hist_qs]) if hist_qs else set()
    raw = re.findall(r"'[^']+'|\"[^\"]+\"|\b\d+(?:\.\d+)?\b|\b[A-Z][a-zA-Z]+\b", q)
    if any(r.lower().strip('\'"') not in ' '.join(hist_qs).lower() for r in raw if not re.match(r'^(What|Which|Who|How|Show|List|Find|Give|Tell|Can|Please|Of|Among|And|Also|Only|Order|Sort|The|For|In|Is|Are|Do|Does|I|Now|Then|Return|Count|Display)$', r)):
        return True
    t = TB[db]; tabs = [x.lower() for x in t['table_names_original']]
    names = set()
    for tb in tabs_new:
        if tb in tabs:
            ti = tabs.index(tb); names |= words(tb)
            names |= {w for _, c in [x for x in t['column_names_original'] if x[0] == ti] for w in words(c)}
    return bool((words(q) - prev) & names)


def flags(cand_sql, prev_sql, q, hist_qs, db):
    c, p = O.comp(cand_sql), O.comp(prev_sql)
    if c is None or p is None: return set()
    F = set(); relax = bool(RELAX.search(q))
    if (p['where'] - c['where']) and not relax and not new_entity(q, hist_qs, db, c['tabs'] - p['tabs']): F.add('R-F')
    try:
        import sqlglot
        from sqlglot import exp
        pt = sqlglot.parse_one(prev_sql.replace('"', "'"), read='sqlite')
        main = next(iter([x.name.lower() for x in pt.find_all(exp.Table)]), None)
    except Exception: main = None
    if main and main not in c['tabs'] and not new_entity(q, hist_qs, db, c['tabs'] - p['tabs']): F.add('R-T')
    if (p['order'] or p['lim']) and not (c['order'] or c['lim']) and not relax: F.add('R-O')
    return F


def judge(a):
    s, g, db = a
    if SPLIT == 'dev':
        from first_error import ts
        return bool(ts((s, g, db)))
    import nodistinct as N
    from transform_probe import canon
    p = N.job((s or '', db))[1]; q = N.job((g, db))[1]
    return p is not None and q is not None and canon(p) == canon(q)


def main():
    # ① gold 自身被判可疑
    G = Counter()
    for d in load_dialogues('sparc', SPLIT):
        it = d['interaction']
        for j in range(1, len(it)):
            f = flags(it[j]['query'], it[j - 1]['query'], it[j]['utterance'], [x['utterance'] for x in it[:j]], d['database_id'])
            G['n'] += 1
            for x in f: G[x] += 1
    print(f'== {SPLIT} ① gold 追问 {G["n"]} 轮,gold 自身被判可疑:' + ', '.join(f'{x} {G[x]}({100*G[x]/G["n"]:.1f}%)' for x in ('R-F', 'R-T', 'R-O')))
    # ②③ 池
    T = [{(str(t['dialog_id']), t['turn_id']): t for t in map(json.loads, open(f'src/runs/{TAG}_{r}/traces.jsonl'))} for r in CH]
    keys = sorted(T[0], key=lambda k: (int(k[0]), k[1])); n = len(keys)
    CF = f'src/experiments/e258_turn_depth/ok_{TAG}.json'      # 判对缓存:与所用轨迹一一对应(train 官方语义 / dev TS)
    if os.path.exists(CF): OK = json.load(open(CF))
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(20) as ex: OK = list(ex.map(judge, [(T[c][k]['pred_sql'] or '', T[c][k]['gold'], T[c][k]['db_id']) for c in range(8) for k in keys], chunksize=16))
        json.dump(OK, open(CF, 'w'))
    ok = {(c, k): bool(OK[c * n + q]) for c in range(8) for q, k in enumerate(keys)}
    S = {(c, k): SR.sig(T[c][k]['pred_sql'] or '', T[c][k]['db_id'], 'sparc') for c in range(8) for k in keys}

    def vote(k, w):
        grp = {}
        for c in range(8):
            if S[(c, k)] is not None and w[c] > 0: grp.setdefault(S[(c, k)], []).append(c)
        if not grp: return min(range(8), key=lambda c: -w[c])
        best = max(grp, key=lambda s: (sum(w[c] for c in grp[s]), -min(grp[s])))
        return min(grp[best])
    sel = {}
    for k in keys: sel[k] = vote(k, [1] * 8)
    C = Counter(); win = Counter(); los = Counter()
    for k in keys:
        if k[1] == 0: continue
        pk = (k[0], k[1] - 1); prev_sql = T[sel[pk]][pk]['pred_sql'] or ''
        q = T[0][k]['question']; hq = [T[0][(k[0], j)]['question'] for j in range(k[1])]; db = T[0][k]['db_id']
        fl = [flags(T[c][k]['pred_sql'] or '', prev_sql, q, hq, db) for c in range(8)]
        for c in range(8):
            C['cand'] += 1; C['wrong'] += not ok[(c, k)]
            for x in fl[c]: C[x] += 1; C[x, 'wrong'] += not ok[(c, k)]
        for rule in ('R-F', 'R-T', 'R-O', 'ALL'):
            hit = [rule in f if rule != 'ALL' else bool(f) for f in fl]
            if not any(hit): continue
            for mode, wv in (('剔除', 0.0), ('半票', 0.5)):
                w = [wv if h else 1.0 for h in hit]
                if mode == '剔除' and all(hit): w = [1.0] * 8
                v1 = vote(k, w); a, b = ok[(sel[k], k)], ok[(v1, k)]
                win[rule, mode] += b and not a; los[rule, mode] += a and not b
    base = C['wrong'] / C['cand']
    print(f'== {SPLIT} ② 追问候选 {C["cand"]},答错基率 {100*base:.1f}%')
    for x in ('R-F', 'R-T', 'R-O'):
        print(f'   {x}:标记 {C[x]}({100*C[x]/C["cand"]:.1f}%),其中答错 {100*C[x, "wrong"]/max(C[x],1):.1f}%')
    print(f'== {SPLIT} ③ 池级(上一轮选中 = 简化多数票):')
    for rule in ('R-F', 'R-T', 'R-O', 'ALL'):
        print(f'   {rule:<4} 剔除 赢/输 {win[rule, "剔除"]}/{los[rule, "剔除"]}   半票 赢/输 {win[rule, "半票"]}/{los[rule, "半票"]}')


if __name__ == '__main__':
    main()
