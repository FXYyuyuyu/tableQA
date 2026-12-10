#!/usr/bin/env python3
"""e158 预测试(零 GPU):指令式标注风格校准(C3 式提示)还有多少空间。

每条习惯 H 定义"适用条件"与"gold 的做法"。量:
  一致率 = train gold 中满足适用条件的轮里,按该做法写的比例(写成指令后,不改坏正确答案的前提);
  可挣   = dev 现役部署 TS 错的轮里,"适用、gold 按该做法、我们没按该做法"的轮数(指令最多能救的量,上界);
  会伤   = dev 现役部署 TS 对的轮里,"适用、gold 没按该做法"的轮数(指令若被严格遵守会改坏的量,上界)。
习惯:
  H1 排序专用聚合不入投影:顶层 ORDER BY 含聚合 → SELECT 不含该聚合(C3 提示 1)
  H2 最值用 ORDER BY … LIMIT 1(而非 = (SELECT MAX/MIN …)):问句含最高级词且 gold 二者居其一
  H3 计数用 COUNT(*)(而非 COUNT(DISTINCT …)):顶层 SELECT 只有一个 COUNT
  H4 按组聚合带分组键:GROUP BY + 聚合 → 投影含分组列
  H5 "names"类问句只给名称列(不附 id):问句含 name(s) 且投影含名称列
  H6 用 JOIN 而非 IN 子查询做关联过滤:gold 二者居其一(C3 提示 2 的反向:避免 IN)
"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, 'src/experiments/e149_oracle_anatomy')
import anatomy as A
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues

SUP = re.compile(r'\b(most|least|highest|lowest|largest|smallest|max|min|maximum|minimum|oldest|youngest|best|worst|top|first|last|greatest|fewest)\b', re.I)


def top(t): return t if isinstance(t, exp.Select) else (t.find(exp.Select) if t is not None else None)


def P(sql):
    try: return sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None


def h1(t, q):
    s = top(t)
    if s is None or not s.args.get('order'): return None
    oaggs = {a.sql().lower() for o in s.args['order'].expressions for a in o.find_all(exp.AggFunc)}
    if not oaggs: return None
    saggs = {a.sql().lower() for e in s.expressions for a in e.find_all(exp.AggFunc)}
    return not (oaggs & saggs)


def h2(t, q):
    if not SUP.search(q): return None
    s = top(t); sq = t.sql().lower() if t is not None else ''
    lim = bool(s is not None and s.args.get('limit') and s.args.get('order'))
    sub = bool(re.search(r'=\s*\(\s*select\s+(max|min)\s*\(', sq))
    if lim == sub: return None
    return lim


def h3(t, q):
    s = top(t)
    if s is None: return None
    cs = [c for e in s.expressions for c in e.find_all(exp.Count)]
    if len(cs) != 1 or len(s.expressions) != 1: return None
    return not isinstance(cs[0].this, exp.Distinct)


def h4(t, q):
    s = top(t)
    if s is None or not s.args.get('group') or not any(e.find(exp.AggFunc) for e in s.expressions): return None
    g = {c.name.lower() for x in s.args['group'].expressions for c in x.find_all(exp.Column)}
    p = {c.name.lower() for e in s.expressions if not e.find(exp.AggFunc) for c in e.find_all(exp.Column)}
    return bool(g & p)


def h5(t, q):
    if not re.search(r'\bnames?\b', q, re.I): return None
    s = top(t)
    if s is None: return None
    cols = [c.name.lower() for e in s.expressions for c in e.find_all(exp.Column)]
    if not any('name' in c for c in cols) or any(isinstance(e, exp.Star) for e in s.expressions): return None
    return not any(re.search(r'(^|_)id$|id$', c) for c in cols)


def h6(t, q):
    sq = t.sql().lower() if t is not None else ''
    has_in = bool(re.search(r'\bin\s*\(\s*select', sq)) and ' not in ' not in sq
    has_join = ' join ' in sq
    if has_in == has_join: return None
    return has_join


HS = {'H1 排序专用聚合不入投影': h1, 'H2 最值用 ORDER BY LIMIT 1': h2, 'H3 计数用 COUNT(*)': h3,
      'H4 按组聚合带分组键': h4, 'H5 问 names 只给名称不附 id': h5, 'H6 关联过滤用 JOIN 不用 IN': h6}


def main():
    D = load_dialogues('sparc', 'train'); cons = defaultdict(Counter)
    for d in D:
        for t in d['interaction']:
            tr = P(t['query'])
            for h, f in HS.items():
                try: v = f(tr, t['utterance'])
                except Exception: v = None
                if v is not None: cons[h][v] += 1
    keys, META, SQL, TSL = A.load('dev')
    Dv = load_dialogues('sparc', 'dev')
    DEP = {(x.split('|')[0], int(x.split('|')[1])): v for x, v in json.load(open('src/experiments/e156_im_anatomy/deploy_ts.json')).items()}
    R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
    by = defaultdict(dict)
    for r in R: by[int(r['dialog_id'])][r['turn_id']] = None
    lines = [l.rstrip('\n') for l in open('src/experiments/e154_ts_hedge/out/pred_e154_X.sql', encoding='utf-8')]
    it = iter(lines); pred = {}
    for i in range(max(by) + 1):
        if i > 0: next(it)
        for j in sorted(by.get(i, {})): pred[(str(i), j)] = next(it)
    print(f'{"习惯":<24}{"train 适用":>9}{"一致率":>8}{"可挣(错轮)":>11}{"会伤(对轮)":>11}')
    for h, f in HS.items():
        c = cons[h]; n = c[True] + c[False]
        gain = hurt = 0
        for k in keys:
            q = Dv[int(k[0])]['interaction'][k[1]]['utterance']
            try: g = f(P(META[k]['gold']), q); o = f(P(pred[k]), q)
            except Exception: continue
            if g is None: continue
            if not DEP[k] and g is True and o is False: gain += 1
            if DEP[k] and g is False: hurt += 1
        print(f'{h:<24}{n:>9}{100*c[True]/max(n,1):>7.1f}%{gain:>11}{hurt:>11}')


if __name__ == '__main__':
    main()
