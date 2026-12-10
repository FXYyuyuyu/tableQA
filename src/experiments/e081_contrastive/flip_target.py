#!/usr/bin/env python3
"""Q1 追问:原簇错就该翻到第二大簇 —— 那 248 轮到底有没有可翻的地方?
      以及:证伪规则是叠加还是单用?全命中剪枝还是命中一条就剪?哪个簇级判断更准?
   Q2:否定/排除类问句的缺陷,检索类候选有没有改善?
"""
import json, os, re, sys, itertools
import numpy as np
from collections import defaultdict, Counter
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, 'src/experiments/e022_constraint_audit')
import networkx as nx
from t2sql import executor
_sv = sys.argv; sys.argv = ['audit.py']
from audit import load_schema  # noqa
sys.argv = _sv
SCH = load_schema('sparc')
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R); NAMES = [c['name'] for c in R[0]['cands']]
SH = ['k6', 'k4', 'k8', 'bge', 'nt1', 'nt2', 'iso', 'NL']
SIGN = np.array([-1, 1, 1, -1, -1, 1], float)
_E = {}
def exq(sql, db):
    k = (db, sql)
    if k not in _E:
        e = executor.run(sql or '', db)
        _E[k] = None if e.status != 'ok' else \
            dict(sig=((tuple(sorted(e.rows)), len(e.columns)) if e.rows
                      else ((), tuple(c.lower() for c in e.columns))),
                 cols=tuple(c.lower() for c in e.columns), n=len(e.rows), ncol=len(e.columns))
    return _E[k]
SQ = [[c['sql'] for c in r['cands']] for r in R]
TS = np.array([[c['ts'] for c in r['cands']] for r in R], int)
def grp(q):
    g = defaultdict(list)
    for i in range(8):
        e = exq(SQ[q][i], R[q]['db_id'])
        if e is not None: g[e['sig']].append(i)
    return g
ORD = [sorted(grp(q).values(), key=lambda m: (-len(m), min(m))) for q in range(N)]
def form(s):
    s = ' ' + re.sub(r'\s+', ' ', (s or '').strip().lower()) + ' '
    return np.array([int(s.count('select') > 1), int('distinct' in s), int(s.count(' join ') >= 2),
                     int(bool(re.search(r'\bgroup by\b', s))),
                     int(bool(re.search(r'\b(count|sum|avg|min|max)\s*\(', s))),
                     int(bool(re.search(r'\bas t\d\b', s)))], float)
def stage2(mem, q):
    if len(mem) < 2: return min(mem)
    cc = Counter(exq(SQ[q][i], R[q]['db_id'])['cols'] for i in mem if exq(SQ[q][i], R[q]['db_id']))
    if cc:
        t = max(cc.items(), key=lambda kv: kv[1])[0]
        mem = [i for i in mem if exq(SQ[q][i], R[q]['db_id'])
               and exq(SQ[q][i], R[q]['db_id'])['cols'] == t] or mem
    return max(mem, key=lambda i: (float(SIGN @ form(SQ[q][i])), -i))
base = np.array([TS[q][stage2(ORD[q][0], q)] if ORD[q] else TS[q][0] for q in range(N)], int)
print(f'基线 QM-TS {100*base.mean():.2f}\n')

# ================= Q1a 胜出簇错的 248 轮,到底有没有地方可翻 =================
print('=' * 76); print('Q1a 胜出簇确实答错的轮次:有没有可翻的目标'); print('=' * 76)
bad = [q for q in range(N) if ORD[q] and not any(TS[q][i] for i in ORD[q][0])]
print(f'  胜出簇确实错:{len(bad)} 轮')
c_only1 = sum(1 for q in bad if len(ORD[q]) == 1)
c_nopool = sum(1 for q in bad if not any(TS[q][i] for i in range(8)))
c_filtered = sum(1 for q in bad if any(TS[q][i] for i in range(8))
                 and not any(TS[q][i] for m in ORD[q] for i in m))
c_in2 = sum(1 for q in bad if len(ORD[q]) >= 2 and any(TS[q][i] for i in ORD[q][1]))
c_in_other = sum(1 for q in bad if any(TS[q][i] for m in ORD[q][1:] for i in m))
print(f'    ① 只有 1 个簇,根本无处可翻      {c_only1:4d} ({100*c_only1/len(bad):5.1f}%)')
print(f'    ② 池中根本没有正确候选           {c_nopool:4d} ({100*c_nopool/len(bad):5.1f}%)')
print(f'    ③ 池中有正确但被空/执行失败过滤掉    {c_filtered:4d} ({100*c_filtered/len(bad):5.1f}%)')
print(f'    ④ **正确答案在第二大簇**          {c_in2:4d} ({100*c_in2/len(bad):5.1f}%)')
print(f'    ⑤ 正确答案在其他任一非胜出簇        {c_in_other:4d} ({100*c_in_other/len(bad):5.1f}%)')
print(f'\n  ⇒ 你的直觉对:**只要能翻,第二大簇就是最好的目标**('
      f'{c_in2}/{c_in_other} = {100*c_in2/max(c_in_other,1):.1f}% 的可翻轮里正确答案就在第二大簇)')
print(f'    但可翻的只有 {c_in_other}/{len(bad)} = {100*c_in_other/len(bad):.1f}%;'
      f'其余 {100*(1-c_in_other/len(bad)):.1f}% 无论翻到哪都是错的。')
# 对照:完美"知道该翻"的收益
per = base.copy()
for q in bad:
    good = [m for m in ORD[q][1:] if any(TS[q][i] for i in m)]
    if good: per[q] = TS[q][stage2(good[0], q)]
print(f'  完美翻转(总能翻到正确簇)⇒ QM-TS {100*per.mean():.2f} (Δ{100*(per.mean()-base.mean()):+.2f})')

# ================= Q1b 剪枝模式:全命中 vs 命中一条,叠加 vs 单用 =================
print('\n' + '=' * 76); print('Q1b 剪枝模式对比(簇级判断准确率 = 被剪的簇确实错的比例)')
print('=' * 76)
_FK = {}
def fkg(db):
    if db not in _FK:
        g = nx.Graph()
        for t in SCH[db]['tab_cols']: g.add_node(t)
        for (t1, c1), (t2, c2) in SCH[db]['fk']: g.add_edge(t1, t2)
        _FK[db] = g
    return _FK[db]
CUES = {'q_not': r'\b(not|never|without|except|excluding|other than|no )\b',
        'q_super': r'\b(the most|the least|the largest|the smallest|the highest|the lowest|'
                   r'maximum|minimum|oldest|youngest|longest|shortest|top)\b',
        'q_distinct': r'\b(different|distinct|unique|various)\b',
        'q_also': r'\b(also|as well|too)\b', 'q_when': r'\b(when|date|year|time)\b',
        'q_list': r'\b(list|what are|which are|show me all|find all|names of|all the)\b',
        'q_sum': r'\b(total|sum of)\b', 'q_pron': r'\b(these|those|them|it|they|their|its)\b'}
CU = [{k: bool(re.search(v, ' ' + re.sub(r'\s+', ' ', (r['question'] or '').lower()) + ' '))
       for k, v in CUES.items()} for r in R]
def props(q, i):
    s = ' ' + re.sub(r'\s+', ' ', (SQ[q][i] or '').lower()) + ' '
    e = exq(SQ[q][i], R[q]['db_id'])
    return {'s_join': ' join ' in s, 's_join2': s.count(' join ') >= 2,
            's_nest': s.count('select') > 1, 's_neg': bool(re.search(r'(!=|<>|\bnot\b)', s)),
            's_order': bool(re.search(r'\border by\b', s)), 's_distinct': 'distinct' in s,
            's_setop': any(k in s for k in ('union', 'intersect', 'except')),
            's_sum': 'sum(' in s.replace(' ', ''),
            'r_empty': bool(e) and e['n'] == 0, 'r_many': bool(e) and e['n'] > 1}
PR = [[props(q, i) for i in range(8)] for q in range(N)]
# 从 rule_mining 复现的高精度规则(cue, cpol, prop, ppol)
RULES = [('q_not', True, 'r_empty', True), ('q_not', True, 's_join', True),
         ('q_super', True, 's_nest', True), ('q_not', True, 's_neg', False),
         ('q_also', True, 's_order', True), ('q_super', True, 's_join2', True),
         ('q_distinct', True, 's_distinct', False), ('q_not', True, 'r_many', False),
         ('q_sum', False, 's_sum', True), ('q_when', True, 's_join2', True),
         ('q_list', True, 's_setop', True), ('q_pron', False, 's_setop', True)]
def fire(rl, q, i):
    ck, cpol, pk, ppol = rl
    return CU[q][ck] == cpol and PR[q][i][pk] == ppol
def cluster_judge(mode, rules):
    """返回 (被剪簇数, 其中确实错的数, 精度)。只看胜出簇是否被剪。"""
    n = ok = 0
    for q in range(N):
        if not ORD[q]: continue
        top = ORD[q][0]
        h = [sum(1 for rl in rules if fire(rl, q, i)) for i in top]
        if mode == 'all':      cut = all(x > 0 for x in h)
        elif mode == 'any':    cut = any(x > 0 for x in h)
        elif mode == 'major':  cut = np.mean([x > 0 for x in h]) > 0.5
        elif mode == 'two':    cut = sum(h) >= 2
        if cut:
            n += 1; ok += (not any(TS[q][i] for i in top))
    return n, ok, ok / max(n, 1)
print(f'  {"剪枝模式":26s} {"被剪胜出簇":>9s} {"确实错":>6s} {"簇级精度":>8s}')
for mode, nm in (('all', '全员命中才剪'), ('major', '过半命中才剪'),
                 ('two', '累计命中≥2条才剪'), ('any', '命中一条就剪')):
    n, ok, p = cluster_judge(mode, RULES)
    print(f'  {nm:26s} {n:9d} {ok:6d} {100*p:7.1f}%')
print(f'\n  单条规则各自的簇级精度(全员命中口径):')
print(f'  {"规则":34s} {"被剪":>5s} {"确实错":>6s} {"精度":>7s}')
for rl in RULES:
    n, ok, p = cluster_judge('all', [rl])
    if n >= 3:
        print(f'  {str(rl):34s} {n:5d} {ok:6d} {100*p:6.1f}%')
n, ok, p = cluster_judge('all', RULES)
print(f'  {"【12 条叠加】":34s} {n:5d} {ok:6d} {100*p:6.1f}%')

# ================= Q2 否定问句:检索类有没有改善 =================
print('\n' + '=' * 76); print('Q2 否定/排除类问句:各通道表现,检索类是否改善'); print('=' * 76)
neg = np.array([CU[q]['q_not'] for q in range(N)])
print(f'  否定类问句 {neg.sum()} 轮({100*neg.mean():.1f}%)')
print(f'  {"通道":26s} {"否定轮 TS":>9s} {"非否定轮 TS":>10s} {"差":>7s}')
for i in range(8):
    a = TS[:, i][neg].mean(); b = TS[:, i][~neg].mean()
    print(f'  {NAMES[i]:26s} {100*a:9.2f} {100*b:10.2f} {100*(a-b):+7.2f}')
print(f'  {"部署规则":26s} {100*base[neg].mean():9.2f} {100*base[~neg].mean():10.2f} '
      f'{100*(base[neg].mean()-base[~neg].mean()):+7.2f}')
orc = np.array([any(TS[q][i] for i in range(8)) for q in range(N)], int)
print(f'  {"池 oracle":26s} {100*orc[neg].mean():9.2f} {100*orc[~neg].mean():10.2f} '
      f'{100*(orc[neg].mean()-orc[~neg].mean()):+7.2f}')
retr = TS[:, :4].mean(1); nt = TS[:, 4:6].mean(1)
print(f'\n  检索四人组平均:否定 {100*retr[neg].mean():.2f} / 非否定 {100*retr[~neg].mean():.2f} '
      f'({100*(retr[neg].mean()-retr[~neg].mean()):+.2f})')
print(f'  no-think 两员平均:否定 {100*nt[neg].mean():.2f} / 非否定 {100*nt[~neg].mean():.2f} '
      f'({100*(nt[neg].mean()-nt[~neg].mean()):+.2f})')
# 训练集里有多少否定类样本可供检索
try:
    ti = json.load(open('src/runs/_transition_index_sparc.json'))
    tot = negn = 0
    for op, items in ti.items():
        for it in items:
            u = (it.get('utterance') or it.get('q') or '') if isinstance(it, dict) else str(it)
            tot += 1; negn += bool(re.search(CUES['q_not'], ' ' + u.lower() + ' '))
    print(f'\n  训练集转移索引:{tot} 条,其中否定类 {negn}({100*negn/max(tot,1):.1f}%)')
    print(f'  ⇒ 检索池里否定类示例{"充足" if negn/max(tot,1) > 0.05 else "**稀缺**"},'
          f'这决定了"检索否定类相似题"这条路可行性')
except Exception as e:
    print('  转移索引读取失败:', e)
