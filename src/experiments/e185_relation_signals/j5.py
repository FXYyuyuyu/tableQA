#!/usr/bin/env python3
"""e185 J5(零 GPU):与投票独立的多轮证据(用户)。现役 8 链(dev 用 e170 部署池),简化数票按对话逐轮选择,选中答案回流。
信号(只在问句类型命中、且投票不确定时介入;"上一轮可信" = 上一轮最大簇票数 ≥ τ):
  S_sub  承接指代("of those / among them / which of these …"):候选结果应落在上一轮选中结果的范围内
         (候选某一非数值列的取值 ⊆ 上一轮某一列的取值,且行数 ≤ 上一轮行数);
         "how many of them / those …":候选为单个计数且 ≤ 上一轮行数。
  S_chg  问句变化 ↔ SQL 变化方向:refine → 条件为上一轮条件的超集;what/how about → 同列换值或换投影(用表不变);
         how many → SELECT 出现 COUNT;order/sort → 出现 ORDER BY;most/least 类 → ORDER BY+LIMIT 或 MAX/MIN。
  S_hist 条件化历史一致:上一轮可信时,成员中"上一轮答案 = 上一轮选中答案"的条数。
A 区分力:触发轮中,正解簇与胜出错簇的信号对比;B 规则模拟:胜出簇违背、而票差 ≤ g 的另一簇满足 → 改选该簇。train 设计,dev 只看。"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e163_first_error', 'src/experiments/e164_flip_band']
import anatomy as A
import flip_band as F
from transform_probe import run, canon
from first_error import parts
from mtsql.data.loader import load_dialogues
import sqlglot
from sqlglot import exp

REFINE = re.compile(r"\b(of|among|from|in) (those|these|them|the above)\b|\bwhich of (those|these|them)\b|\bwhich ones?\b|\b(those|these) (that|who|which|with|whose)\b|\bonly\b", re.I)
COUNTPREV = re.compile(r"\bhow many (of )?(those|these|them|they)\b|\bhow many\b.*\b(of )?(those|these|them)\b|\b(count|number of) (those|these|them)\b", re.I)
REPLACE = re.compile(r"\b(what|how) about\b|\binstead\b", re.I)
HOWMANY = re.compile(r"\bhow many\b|\bcount\b|\bnumber of\b", re.I)
ORDER = re.compile(r"\b(order|sort|sorted|ascending|descending|alphabetical)\b", re.I)
SUPER = re.compile(r"\b(most|least|highest|lowest|largest|smallest|oldest|youngest|maximum|minimum|top|fewest|greatest)\b", re.I)


def isnum(v):
    try: float(v); return True
    except Exception: return False


def within(cur, prev):
    if cur is None or prev is None: return None
    if not cur: return True
    if len(cur) > len(prev): return False
    ccols, pcols = list(zip(*cur)), list(zip(*prev)) if prev else []
    if not pcols: return False
    for cc in ccols:
        if all(isnum(v) for v in cc): continue
        sc = set(map(str, cc))
        if any(sc <= set(map(str, pc)) for pc in pcols): return True
    return False


def count_ok(cur, prev):
    if cur is None or prev is None: return None
    if len(cur) != 1 or len(cur[0]) != 1 or not isnum(cur[0][0]): return False
    return float(cur[0][0]) <= len(prev)


def has_agg(sql, kind):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return False
    s = t if isinstance(t, exp.Select) else (t.find(exp.Select) if t else None)
    if s is None: return False
    if kind == 'count': return any(e.find(exp.Count) for e in s.expressions)
    if kind == 'order': return bool(s.args.get('order'))
    if kind == 'super': return bool(s.args.get('order') and s.args.get('limit')) or bool(t.find(exp.Max) or t.find(exp.Min))
    return False


def chg_ok(q, cur_sql, prev_sql):
    pc, pp = parts(cur_sql or ''), parts(prev_sql or '')
    if pc is None or pp is None: return None
    if REFINE.search(q): return pc['conds'] >= pp['conds'] and pc['conds'] != pp['conds'] or bool(pc['setop'])
    if REPLACE.search(q): return pc['tabs'] == pp['tabs'] and (pc['conds'] != pp['conds'] or pc['proj'] != pp['proj'])
    if HOWMANY.search(q): return has_agg(cur_sql, 'count')
    if ORDER.search(q): return has_agg(cur_sql, 'order')
    if SUPER.search(q): return has_agg(cur_sql, 'super')
    return None


def load(split):
    if split == 'train':
        F.VARIANTS = {}
        keys, OK, SIG, FORM = F.load_train()
        _, META, SQL, _ = A.load('train')
        mids = json.load(open('src/experiments/e147_train_mirror/mirror_ids.json')); D = load_dialogues('sparc', 'train')
        Q = {k: D[mids[int(k[0])]]['interaction'][k[1]]['utterance'] for k in keys}
        names = list(A.NM)
        S = {(n, k): SQL[(n, k)] for n in names for k in keys}
    else:
        F.VARIANTS = {'e170槽3': ('x', 'e057首轮池', 'e170d_shapefirst_vhfollow')}
        keys, OK, SIG, FORM, _ = F.load_dev()
        _, META, SQL, _ = A.load('dev')
        CH = json.load(open('src/experiments/reserve_pool/chan_eval.json'))
        R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl')]
        t_of = {(str(r['dialog_id']), r['turn_id']): t for t, r in enumerate(R)}
        Q = {(str(r['dialog_id']), r['turn_id']): r['question'] for r in R}
        names = ['e170槽3' if n == 'e057首轮池' else n for n in A.NM]
        S = {(n, k): SQL[(n, k)] for n in A.NM for k in keys}
        for k in keys: S[('e170槽3', k)] = CH['e170d_shapefirst_vhfollow']['sql'].get(str(t_of[k]), '') or ''
    jobs = sorted({(S[(n, k)], META[k]['db']) for n in names for k in keys})
    with ProcessPoolExecutor(max_workers=20) as ex: RAW = dict(ex.map(run, jobs, chunksize=64))
    return keys, OK, SIG, FORM, META, S, Q, names, RAW


def simulate(keys, OK, SIG, FORM, S, Q, names, RAW, META, rule, gmax, tau):
    by = defaultdict(list)
    for k in keys: by[k[0]].append(k)
    ok, fire = {}, Counter()
    for d, ks in by.items():
        ks = sorted(ks, key=lambda k: k[1]); prev = None
        for k in ks:
            g = defaultdict(list)
            for n in names:
                if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
            if not g: ok[k] = OK[(names[0], k)]; prev = None; continue
            order = sorted(g, key=lambda s: (-len(g[s]), min(names.index(n) for n in g[s])))
            win = order[0]
            rep = lambda s: max(g[s], key=lambda n: (FORM[(n, k)], -names.index(n)))
            pick = win
            if prev is not None and len(g) >= 2 and prev['top'] >= tau:
                q = Q[k]; prows = RAW.get((prev['sql'], prev['db'])); psig = prev['sig']; pk = prev['k']
                def val(s):
                    r = RAW.get((S[(rep(s), k)], META[k]['db']))
                    if rule == 'sub':
                        if COUNTPREV.search(q): return count_ok(r, prows)
                        if REFINE.search(q): return within(r, prows)
                        return None
                    if rule == 'chg': return chg_ok(q, S[(rep(s), k)], prev['sql'])
                    if rule == 'hist': return sum(SIG[(n, pk)] is not None and SIG[(n, pk)] == psig for n in g[s])
                vw = val(win)
                if vw is not None:
                    alts = [s for s in order[1:] if len(g[win]) - len(g[s]) <= gmax]
                    if rule == 'hist':
                        better = [s for s in alts if val(s) > vw]
                    else:
                        better = [s for s in alts if vw is False and val(s) is True]
                    if better:
                        pick = better[0]; fire['开火'] += 1
                        fire['改对'] += OK[(rep(pick), k)] and not OK[(rep(win), k)]
                        fire['改错'] += OK[(rep(win), k)] and not OK[(rep(pick), k)]
            r = rep(pick); ok[k] = OK[(r, k)]
            prev = dict(sql=S[(r, k)], db=META[k]['db'], sig=pick, k=k, top=len(g[win]))
    return ok, fire


def im(keys, ok):
    D = defaultdict(list)
    for k in keys: D[k[0]].append(k)
    return 100 * sum(all(ok[k] for k in ks) for ks in D.values()) / len(D)


def coverage(keys, Q):
    uk = [k for k in keys if k[1] > 0]
    c = Counter()
    for k in uk:
        q = Q[k]
        c['承接指代(范围)'] += bool(REFINE.search(q)); c['承接计数'] += bool(COUNTPREV.search(q))
        c['what/how about'] += bool(REPLACE.search(q)); c['how many'] += bool(HOWMANY.search(q))
        c['order'] += bool(ORDER.search(q)); c['最高级'] += bool(SUPER.search(q))
    return len(uk), c


def gold_validity(keys, META, Q, RAW_g):
    """问句类型规则在 gold 上的成立率(gold 当前结果 vs gold 上一轮结果)。"""
    c = Counter()
    for k in keys:
        if k[1] == 0: continue
        p = (k[0], k[1] - 1)
        cur, prev = RAW_g.get(k), RAW_g.get(p)
        q = Q[k]
        if COUNTPREV.search(q):
            r = count_ok(cur, prev); c[('承接计数', r)] += 1
        elif REFINE.search(q):
            r = within(cur, prev); c[('承接指代(范围)', r)] += 1
        r2 = chg_ok(q, META[k]['gold'], META[p]['gold'])
        if r2 is not None: c[('变化方向', r2)] += 1
    for nm in ('承接指代(范围)', '承接计数', '变化方向'):
        t, f = c[(nm, True)], c[(nm, False)]
        print(f'     {nm:<12} gold 满足 {t} / 不满足 {f}({100*t/max(t+f,1):.0f}%)')


def main():
    for split in ('train', 'dev'):
        keys, OK, SIG, FORM, META, S, Q, names, RAW = load(split)
        with ProcessPoolExecutor(max_workers=16) as ex:
            gr = dict(ex.map(run, sorted({(META[k]['gold'], META[k]['db']) for k in keys}), chunksize=32))
        RAW_g = {k: gr[(META[k]['gold'], META[k]['db'])] for k in keys}
        n, cov = coverage(keys, Q)
        base, _ = simulate(keys, OK, SIG, FORM, S, Q, names, RAW, META, 'none', 0, 99)
        print(f'\n######## {split}:追问 {n} 轮;简化数票 {100*np.mean(list(base.values())):.2f} / IM {im(keys, base):.2f}')
        print('  问句类型覆盖(追问轮):' + ' / '.join(f'{a} {b}' for a, b in cov.items()))
        print('  规则在 gold 上的成立率:'); gold_validity(keys, META, Q, RAW_g)
        print('  规则模拟(相对简化数票 赢/输;开火 改对 / 改错)')
        for rule in ('sub', 'chg', 'hist'):
            for tau in (0, 6, 7):
                for gmax in (1, 2, 8):
                    ok, fire = simulate(keys, OK, SIG, FORM, S, Q, names, RAW, META, rule, gmax, tau)
                    w = sum(ok[k] and not base[k] for k in keys); l = sum(base[k] and not ok[k] for k in keys)
                    print(f'     {rule:<5} 上一轮票≥{tau} 票差≤{gmax}  开火 {fire["开火"]:>3}(改对 {fire["改对"]} / 改错 {fire["改错"]})  '
                          f'QM {100*np.mean(list(ok.values())):.2f}({w}/{l})  IM {im(keys, ok):.2f}')


if __name__ == '__main__':
    main()
