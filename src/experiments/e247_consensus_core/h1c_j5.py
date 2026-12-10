#!/usr/bin/env python3
"""e247 第 6 点:形状修正覆盖面的两个候选习惯,先在 train 全量 gold 上测一致率(J5,改写不经投票,须 gold 遵守率远高于 50%)。
C1(H1b 扩展):问句里的计数词只出现在"排序短语"里(sorted/ordered by the number of…、in descending order of the count…、
   the most/greatest/highest number…)时,不算"要计数",仍删只用于排序的 SELECT 聚合。
   另测非聚合排序键:SELECT 中只用于排序的列,其在问句中的提及只在排序短语内 → 删。
C2("每个 X 的数量"):SELECT = 分组键 + 单个聚合,问句含 each/per/for every/for each → gold 是否不带分组键。
报:适用轮数、gold 违反习惯(改写会伤)占比。"""
import os, re, sys
from collections import Counter
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths; bootstrap_paths()
import sqlglot
from sqlglot import exp
from mtsql.data.loader import load_dialogues

ASK = re.compile(r'\b(number|numbers|how many|count|counts|total|amount|sum|average|avg|mean)\b', re.I)
SORTP = re.compile(r'(\b(sort|sorted|sorting|order|ordered|ordering|rank|ranked|ranking|arrange|arranged|list(?:ed)?)\b[^.?;]*?\b(by|of|on|according to)\b'
                   r'|\b(ascending|descending|increasing|decreasing|alphabetical)\b[^.?;]*?\b(of|by)\b'
                   r'|\b(the\s+)?(most|greatest|largest|highest|biggest|least|fewest|smallest|lowest|top)\b)'
                   r'(\s+(the|their|its|his|her))?\s+(number|numbers|count|counts|total|amount|sum|average)\b(\s+of\s+[\w\s]+?)?(?=$|[,.?;]|\s+(and|in|from|with)\b)',
                   re.I)
EACH = re.compile(r'\b(each|per|for every|for each|every)\b', re.I)


def strip_sort(q): return SORTP.sub(' ', q)


def top(sql):
    try: t = sqlglot.parse_one(sql, read='sqlite')
    except Exception: return None
    return t if isinstance(t, exp.Select) else None


def order_agg_in_select(s):
    if not s.args.get('order'): return False
    oaggs = {a.sql().lower() for o in s.args['order'].expressions for a in o.find_all(exp.AggFunc)}
    return any(isinstance(e.this if isinstance(e, exp.Alias) else e, exp.AggFunc) and (e.this if isinstance(e, exp.Alias) else e).sql().lower() in oaggs
               for e in s.expressions)


def main():
    D = load_dialogues('sparc', 'train'); C = Counter()
    for d in D:
        for t in d['interaction']:
            g, q = t['query'], t['utterance']; s = top(g)
            if s is None: continue
            # C1:gold 有 ORDER BY 聚合、SELECT 有非聚合项、问句含计数词但全部落在排序短语里
            if s.args.get('order') and any(o.find(exp.AggFunc) for o in s.args['order'].expressions) and any(not e.find(exp.AggFunc) for e in s.expressions):
                if ASK.search(q):
                    if not ASK.search(strip_sort(q)):
                        C['C1 适用'] += 1; C['C1 gold 保留排序聚合'] += order_agg_in_select(s)
                    else:
                        C['H1b 不适用(真要计数)'] += 1; C['H1b 不适用·gold 保留'] += order_agg_in_select(s)
                else:
                    C['H1b 适用'] += 1; C['H1b gold 保留'] += order_agg_in_select(s)
            # C2:gold 是 GROUP BY 单键 + 单个聚合的形态(带键或不带键),问句含 each/per
            gb = s.args.get('group')
            if gb and len(gb.expressions) == 1 and not s.args.get('order') and not s.args.get('having') and EACH.search(q):
                key = gb.expressions[0]
                aggs = [e for e in s.expressions if (e.this if isinstance(e, exp.Alias) else e).find(exp.AggFunc)]
                non = [e for e in s.expressions if e not in aggs]
                if len(aggs) == 1 and len(non) <= 1:
                    C['C2 适用'] += 1
                    if non:
                        C['C2 gold 带分组键或其他列'] += 1
                        if isinstance(non[0].this if isinstance(non[0], exp.Alias) else non[0], exp.Column) and \
                                (non[0].this if isinstance(non[0], exp.Alias) else non[0]).name.lower() == getattr(key, 'name', '').lower():
                            C['C2 gold 带的正是分组键'] += 1
    for k in ('H1b 适用', 'H1b gold 保留', 'H1b 不适用(真要计数)', 'H1b 不适用·gold 保留', 'C1 适用', 'C1 gold 保留排序聚合',
              'C2 适用', 'C2 gold 带分组键或其他列', 'C2 gold 带的正是分组键'):
        print(f'  {k:<24} {C[k]}')
    print(f'  ⇒ C1 改写会伤(gold 保留)占 {100*C["C1 gold 保留排序聚合"]/max(C["C1 适用"],1):.1f}%;'
          f'H1b 对照 {100*C["H1b gold 保留"]/max(C["H1b 适用"],1):.1f}%;真要计数时 gold 保留 {100*C["H1b 不适用·gold 保留"]/max(C["H1b 不适用(真要计数)"],1):.1f}%')
    print(f'  ⇒ C2 "每个 X 的数量" gold 带分组键 {100*C["C2 gold 带分组键或其他列"]/max(C["C2 适用"],1):.1f}%(删键改写会伤的比例)')


if __name__ == '__main__':
    main()
