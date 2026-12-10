#!/usr/bin/env python3
"""e106 阶段 A(离线,零模型调用):票数何时不可信?判案的理论上限与盈亏线;结构契合否决。

1. 结构契合规则在训练集 gold 上校准(成立率 ≥95% 且适用 ≥100 例才保留,事先固定)
2. 触发条件 T1 胜团未过半 / T2 平票 / T3 结构不契合 / 并集:开火轮数、数票正确率、正解位置、盈亏线
3. 结构契合否决 与 已有配置 F 训练集证伪剪枝:端到端(全部轮 / 仅触发轮)
4. 止损门 A:决定哪些判法进入阶段 B
"""
import json, os, re, sys
import numpy as np
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'e105_vote_refine'))
from common import (NT, DB, QUES, SQL, TS, OLD, OLD8B, P16, ROOT, ORIG, pick, rep, ok_of, compare, im_of,
                    run_sql)
from mtsql.data.loader import load_dialogues

CORE6 = ['r6', 'e057', 'e007', 'e043', 'r8b', 'r11']
POOLS = {'旧池 6·锚 r8b(基准)': OLD8B, '旧池 6': OLD, '全部 16(8→8b)': P16, '〔dev 挑选〕小池 6': CORE6}
BASE = '旧池 6·锚 r8b(基准)'
HOLD_MIN, SUP_MIN, GATE_A = 0.95, 100, 0.65

CUE = {'count': r'\b(how many|number of|count of|total number)\b',
       'avg': r'\b(average|mean)\b', 'sum': r'\b(total|sum of)\b',
       'each': r'\b(each|per|for every|respectively|by each|for all|group)\b',
       'super': r'\b(the most|the least|the largest|the smallest|the highest|the lowest|maximum|minimum|'
                r'oldest|youngest|longest|shortest|top|best|worst)\b',
       'list': r'\b(list|what are|which are|show me all|find all|names of|all the)\b'}


def cues(q):
    s = ' ' + re.sub(r'\s+', ' ', (q or '').lower()) + ' '
    return {k: bool(re.search(v, s)) for k, v in CUE.items()}


_AGG = re.compile(r'\b(count|sum|avg|min|max)\s*\(', re.I)
RULES = {
    'S1 计数问句→单行单列': (lambda c: c['count'] and not c['each'],
                      lambda sql, r: len(r[1]) == 1 and len(r[0]) == 1),
    'S2 平均/总和问句→单行': (lambda c: (c['avg'] or c['sum']) and not c['each'] and not c['count'],
                       lambda sql, r: len(r[1]) == 1),
    'S3 分组聚合问句→至少两列': (lambda c: c['each'] and (c['count'] or c['avg'] or c['sum']),
                        lambda sql, r: len(r[0]) >= 2),
    'S4 极值问句→不超过3行': (lambda c: c['super'] and not c['each'] and not c['count'],
                       lambda sql, r: len(r[1]) <= 3),
    'S5 列举问句→不是单个聚合值': (lambda c: c['list'] and not (c['count'] or c['avg'] or c['sum'] or c['super']),
                         lambda sql, r: not (_AGG.search(sql or '') and len(r[1]) == 1 and len(r[0]) == 1)),
}

# ---------------------------------------------------------------- 1. 校准
print('结构契合规则:在训练集 gold 上校准 …', flush=True)
CAL = {k: Counter() for k in RULES}
for d in load_dialogues('sparc', 'train'):
    db = d['database_id']
    for turn in d['interaction']:
        c = cues(turn['utterance'])
        app = [k for k, (cond, _) in RULES.items() if cond(c)]
        if not app:
            continue
        res = run_sql(ORIG(db), turn['query'])
        if res is None:
            continue
        for k in app:
            CAL[k][bool(RULES[k][1](turn['query'], res))] += 1
KEPT = []
print(f'  {"规则":<22}{"适用":>7}{"成立率":>9}   (门槛:成立率 ≥{100*HOLD_MIN:.0f}% 且适用 ≥{SUP_MIN})')
for k, c in CAL.items():
    n = c[True] + c[False]; h = c[True] / max(n, 1)
    keep = h >= HOLD_MIN and n >= SUP_MIN
    KEPT += [k] if keep else []
    print(f'  {k:<20}{n:7d}{100*h:8.1f}%   {"保留" if keep else "舍弃"}')


def violates(t, route):
    """该候选的原库执行结果是否违反任一保留的结构契合规则。报错视为不契合。"""
    c = cues(QUES[t])
    app = [k for k in KEPT if RULES[k][0](c)]
    if not app:
        return False
    res = run_sql(ORIG(DB[t]), SQL[route][t])
    if res is None:
        return True
    return any(not RULES[k][1](SQL[route][t], res) for k in app)


# ---------------------------------------------------------------- 已有:配置 F 训练集证伪剪枝
def load_f_hit():
    try:
        for p in ('src/experiments/e081_contrastive', 'src/experiments/e022_constraint_audit'):
            sys.path.insert(0, os.path.join(ROOT, p))
        cwd = os.getcwd(); os.chdir(ROOT)
        src = open('src/experiments/e081_contrastive/rule_search2.py', encoding='utf-8').read() \
            .split('# ---------- train ----------')[0]
        ns = {'__name__': 'rs2_head'}
        _argv = sys.argv; exec(compile(src, 'rs2_head', 'exec'), ns); sys.argv = _argv
        os.chdir(cwd)
        rules = json.load(open(os.path.join(ROOT, 'src/experiments/e081_contrastive/_train_rules.json')))
        CN, PN = list(ns['CUES']), ns['PROPN']

        def hit(t, route):
            res = run_sql(ORIG(DB[t]), SQL[route][t])
            cv = ns['cue_vec'](QUES[t])
            pv = ns['prop_vec'](SQL[route][t], DB[t], len(res[1]) if res else 0, len(res[0]) if res else 0,
                                res is not None)

            def gc(name):
                if name == '<any>':
                    return True
                inv = name.endswith('(无)'); nm = name[:-3] if inv else name
                v = cv[CN.index(nm)]; return (not v) if inv else v

            def gp(name):
                inv = name.endswith('(无)'); nm = name[:-3] if inv else name
                v = pv[PN.index(nm)]; return (not v) if inv else v
            return any(gc(c) and gp(p1) and (p2 is None or gp(p2)) for _, _, c, p1, p2 in rules)
        return hit
    except Exception as e:
        print('  (配置 F 证伪剪枝加载失败,跳过:', str(e)[:120], ')')
        return None


F_HIT = load_f_hit()


# ---------------------------------------------------------------- 2. 触发与盈亏线
def turn_info(runs, t):
    k, best, g = pick(runs, t)
    if not g:
        return None
    order = sorted(g, key=lambda s: (len(g[s]), -min(g[s])), reverse=True)
    top1, top2 = order[0], (order[1] if len(order) > 1 else None)
    return dict(k=k, g=g, top1=top1, top2=top2,
                T1=len(g[top1]) <= len(runs) / 2,
                T2=top2 is not None and len(g[top1]) == len(g[top2]),
                T3=violates(t, runs[k]))


OUT = {'kept_rules': KEPT, 'calibration': {k: dict(CAL[k]) for k in CAL}, 'pools': {}}
for pname, runs in POOLS.items():
    INFO = [turn_info(runs, t) for t in range(NT)]
    print(f'\n{"="*104}\n【{pname}】数票 {100*ok_of(runs).mean():.2f}')
    print(f'  {"触发":<14}{"开火":>6}{"占比":>7}{"数票对":>8}{"正解在池":>9}{"在胜团":>8}{"在前两簇":>9}'
          f'{"  团间 n1/n2 → p*":>20}{"  团内 m1/m2 → m*":>20}')
    rows = {}
    for tname in ('T1 胜团未过半', 'T2 平票', 'T3 结构不契合', 'T 并集'):
        key = tname.split()[0]
        fired = [t for t, x in enumerate(INFO) if x and (x[key] if key != 'T' else (x['T1'] or x['T2'] or x['T3']))]
        if not fired:
            print(f'  {tname:<12}     0'); continue
        vote = np.mean([TS[runs[INFO[t]['k']]][t] for t in fired])
        orc = np.mean([any(TS[r][t] for r in runs) for t in fired])
        inw = np.mean([any(TS[runs[i]][t] for i in INFO[t]['g'][INFO[t]['top1']]) for t in fired])
        in2 = np.mean([any(TS[runs[i]][t] for s in (INFO[t]['top1'], INFO[t]['top2']) if s is not None
                           for i in INFO[t]['g'][s]) for t in fired])
        n1 = n2 = m1 = m2 = 0
        for t in fired:
            x = INFO[t]; g = x['g']
            c1 = TS[runs[x['k']]][t]
            if x['top2'] is not None:
                c2 = TS[runs[rep(runs, t, g[x['top2']])]][t]
                n1 += c1 and not c2; n2 += c2 and not c1
            mem = g[x['top1']]
            if any(TS[runs[i]][t] for i in mem) and not all(TS[runs[i]][t] for i in mem):
                m1 += c1; m2 += not c1
        ps = n1 / max(n1 + n2, 1); ms = m1 / max(m1 + m2, 1)
        print(f'  {tname:<12}{len(fired):6d}{100*len(fired)/NT:6.1f}%{100*vote:7.1f}%{100*orc:8.1f}%{100*inw:7.1f}%'
              f'{100*in2:8.1f}%{n1:>9d}/{n2:<3d}→{100*ps:5.1f}%{m1:>9d}/{m2:<3d}→{100*ms:5.1f}%')
        rows[tname] = dict(fired=len(fired), vote=float(vote), oracle=float(orc), in_winner=float(inw),
                           in_top2=float(in2), n1=n1, n2=n2, p_star=ps, m1=m1, m2=m2, m_star=ms)

    # ---------------------------------------------------------------- 3. 否决
    base = ok_of(runs)
    fired_any = np.array([bool(x and (x['T1'] or x['T2'] or x['T3'])) for x in INFO])

    def veto_picker(bad_fn, scope):
        def f(t):
            x = INFO[t]
            if not x or len(x['g']) < 2 or (scope == 'fired' and not fired_any[t]):
                return x['k'] if x else 0
            g = x['g']
            if bad_fn == 'fit':
                reps = {s: rep(runs, t, m) for s, m in g.items()}
                bad = {s: violates(t, runs[reps[s]]) for s in g}
            else:                                   # 配置 F:整簇成员全部命中才剪
                reps = {s: rep(runs, t, m) for s, m in g.items()}
                bad = {s: all(F_HIT(t, runs[i]) for i in m) for s, m in g.items()}
            if all(bad.values()) or not any(bad.values()):
                return x['k']
            keep = [s for s in g if not bad[s]]
            return reps[max(keep, key=lambda s: (len(g[s]), -min(g[s])))]
        return f
    vrows = {}
    for vname, fn in (('结构契合否决', 'fit'), ('配置F证伪剪枝', 'F')):
        if fn == 'F' and F_HIT is None:
            continue
        for scope in ('all', 'fired'):
            ok = ok_of(runs, veto_picker(fn, scope)); c = compare(ok, base)
            label = f'{vname}·{"全部轮" if scope == "all" else "仅触发轮"}'
            print(f'  {label:<22} {100*ok.mean():.2f}(IM {im_of(ok):.2f} vs {im_of(base):.2f}) Δ {c["delta"]:+.2f} '
                  f'赢/输 {c["win"]}/{c["loss"]} 精度 {c["prec"]:.0f}% [{c["lo"]:+.2f},{c["hi"]:+.2f}] P {c["p"]:.0f}%')
            vrows[label] = dict(qm=100 * float(ok.mean()), im=im_of(ok), **c)
    OUT['pools'][pname] = dict(triggers=rows, veto=vrows)

# ---------------------------------------------------------------- 4. 止损门 A
u = OUT['pools'][BASE]['triggers'].get('T 并集')
print(f'\n{"="*104}\n【止损门 A】(基准池,触发并集)')
if u:
    j1 = u['p_star'] < GATE_A and u['n2'] >= 10
    j2 = u['m_star'] < GATE_A and u['m2'] >= 10
    print(f'  J1 团间仲裁:盈亏线 p* = {100*u["p_star"]:.1f}%,可救 n2 = {u["n2"]} ⇒ {"进入阶段 B" if j1 else "不进入"}')
    print(f'  J2 团内选代表:盈亏线 m* = {100*u["m_star"]:.1f}%,可救 m2 = {u["m2"]} ⇒ {"进入阶段 B" if j2 else "不进入"}')
    print('  J3 带证据重生成:无离线盈亏线,按设计进入阶段 B 试点')
    OUT['gate_A'] = dict(J1=j1, J2=j2, J3=True)
json.dump(OUT, open(os.path.join(HERE, 'trigger_screen.json'), 'w'), ensure_ascii=False, indent=1,
          default=lambda o: o.item() if hasattr(o, 'item') else str(o))
print('写出', os.path.join(HERE, 'trigger_screen.json'))
