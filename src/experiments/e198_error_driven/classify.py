#!/usr/bin/env python3
"""e198 错误驱动(用户第 3 点)第一步:train 镜像集、e170 池、官方口径标签(e193)。
两类轮:SEL = 池中有正解但简化数票选错;GEN = 多数链(≥5/8)答错(含全错)。
对每轮比较 gold 与"胜出答案"(SEL)/"最多链给出的错答案"(GEN)的 AST 成分差(去表限定、小写):
  投影列 多 / 少、SELECT 聚合多 / 少、表 多 / 少、WHERE 条件 少 / 多 / 改(同列不同值或运算)、继承丢失(gold 保留了上一轮 gold 的条件而答案没有)/
  继承多余(答案保留了上一轮 gold 有、本轮 gold 去掉的条件)、GROUP / HAVING / ORDER / LIMIT 差、嵌套 / 集合运算差、只差 DISTINCT。
输出 cases_<split>.jsonl(含问句、上一轮问句、gold、上一轮 gold、答案、成分差)与汇总;供人工抽读写"缺失步骤"。"""
import json, os, sys
from collections import Counter, defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e187_answer_type', 'src/experiments/e149_oracle_anatomy', 'src/experiments/e164_flip_band',
                'src/experiments/e147_train_mirror', 'src/experiments/e184_sync_gate', 'src/experiments/e191_change_select']
from upper import load
from ask import items
import change_vote as CV


def comp(sql):
    c = CV.comps(sql)
    if c is None or 'setop' in c: return c
    c = dict(c)
    c['wcol'] = {}
    for x in c['where']:
        c['wcol'].setdefault(CV._fp(x).split('#')[0], set()).add(x)
    c['agg'] = frozenset(x for x in c['sel'] if any(f in x for f in ('count(', 'sum(', 'avg(', 'max(', 'min(')))
    return c


def diff(g, a, gp):
    if g is None or a is None: return ['无法解析']
    if 'setop' in g or 'setop' in a: return ['集合运算差'] if ('setop' in g) != ('setop' in a) else ['集合运算内部差']
    out = []
    if len(a['sel']) > len(g['sel']): out.append('投影列多')
    if len(a['sel']) < len(g['sel']): out.append('投影列少')
    if len(a['sel']) == len(g['sel']) and a['sel'] != g['sel']: out.append('投影列不同')
    if a['agg'] - g['agg'] and len(a['sel']) > len(g['sel']): out.append('SELECT 多聚合')
    if g['tab'] - a['tab']: out.append('表少')
    if a['tab'] - g['tab']: out.append('表多')
    gw, aw = {CV._fp(x) for x in g['where']}, {CV._fp(x) for x in a['where']}
    gc, ac = set(g['wcol']), set(a['wcol'])
    if gc - ac: out.append('条件少')
    if ac - gc: out.append('条件多')
    if (gc & ac) and gw != aw and not (gc - ac) and not (ac - gc): out.append('条件改(值/运算)')
    if gp is not None and 'setop' not in gp:
        pc = set(comp_cache(gp).get('wcol', {})) if comp_cache(gp) else set()
        if (pc & gc) - ac: out.append('继承丢失')
        if (pc & ac) - gc: out.append('继承多余')
    if g['group'] != a['group']: out.append('GROUP 差')
    if g['having'] != a['having']: out.append('HAVING 差')
    if bool(g['order']) != bool(a['order']) or g['limit'] != a['limit']: out.append('ORDER/LIMIT 差')
    elif g['order'] and a['order'] and [d for _, d in g['order']] != [d for _, d in a['order']]: out.append('排序方向差')
    if (g['nsub'] > 0) != (a['nsub'] > 0): out.append('嵌套差')
    if not out and g['distinct'] != a['distinct']: out.append('只差 DISTINCT')
    return out or ['成分相同(取值/连接细节)']


_CC = {}
def comp_cache(s):
    if s not in _CC: _CC[s] = comp(s)
    return _CC[s]


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else 'train'
    keys, OK, SIG, FORM, META, SQ, pool = load(split)
    if split == 'train':
        ND = json.load(open('src/experiments/e193_baserate/nd_labels_train.json')); lab = lambda n, k: ND[f'{n}|{k[0]}|{k[1]}']
    else:
        lab = lambda n, k: OK[(n, k)]
    Q = {k: (prev, q) for k, prev, q in items(split)}
    rep = lambda mem, k: max(mem, key=lambda n: (FORM[(n, k)], -pool.index(n)))
    cases = []; cnt = {'SEL': Counter(), 'GEN': Counter()}; ntype = Counter()
    for k in keys:
        g = defaultdict(list)
        for n in pool:
            if SIG[(n, k)] is not None: g[SIG[(n, k)]].append(n)
        if not g: continue
        w = max(g, key=lambda s: (len(g[s]), -min(pool.index(n) for n in g[s])))
        wr = rep(g[w], k); nwrong = sum(not lab(n, k) for n in pool)
        right = [n for n in pool if lab(n, k)]
        if not lab(wr, k) and right: t, ans = 'SEL', wr
        elif nwrong >= 5:
            wg = [s for s in g if not lab(rep(g[s], k), k)]
            if not wg: continue
            t, ans = 'GEN', rep(g[max(wg, key=lambda s: len(g[s]))], k)
        else: continue
        ntype[t] += 1
        gold = META[k]['gold']; pk = (k[0], k[1] - 1); gp = META[pk]['gold'] if k[1] > 0 else None
        d = diff(comp_cache(gold), comp_cache(SQ[(ans, k)]), gp)
        for x in d: cnt[t][x] += 1
        cases.append(dict(type=t, key=list(k), db=META[k]['db'], prev_q=Q[k][0], q=Q[k][1], gold=gold, prev_gold=gp,
                          ans=SQ[(ans, k)], ans_chain=ans, diff=d, right_chains=right, nwrong=nwrong,
                          right_sql=SQ[(right[0], k)] if right else None))
    with open(f'src/experiments/e198_error_driven/cases_{split}.jsonl', 'w', encoding='utf-8') as f:
        for c in cases: f.write(json.dumps(c, ensure_ascii=False) + '\n')
    for t in ('SEL', 'GEN'):
        print(f'## {split} {t}:{ntype[t]} 轮(首轮 {sum(c["type"] == t and c["key"][1] == 0 for c in cases)})')
        print('   ' + ' / '.join(f'{a} {b}({100*b/ntype[t]:.0f}%)' for a, b in cnt[t].most_common()))


if __name__ == '__main__':
    main()
