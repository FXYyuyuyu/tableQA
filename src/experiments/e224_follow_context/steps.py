#!/usr/bin/env python3
"""e224 第 2 点(零 GPU):反思 STEPS(模型从问句到正确 SQL 的 3–5 步)的流程结构,首轮 vs 追问;与六行程式字段对照。
步骤按首个动作词归类(自然语言文本,词表归类);报每类出现率、第一步是什么、追问轮中"先处理上一轮查询"的比例与位置。"""
import json, re
from collections import Counter
CAT = [('上下文:沿用/修改上一轮', r'\b(previous|prior|earlier|retain|reuse|build on|existing query|from step|last query|carry|keep the)\b'),
       ('意图/答案形状', r'\b(identify what|determine what|understand|interpret|the question asks|goal|intent|asks for)\b'),
       ('定位表/列/取值', r'\b(locate|identify the (table|column)|find the (table|column)|columns? (needed|required)|tables? (needed|involved)|value)\b'),
       ('连接', r'\bjoin'), ('过滤条件', r'\b(filter|where|condition|restrict)\b'), ('分组/聚合', r'\b(group|count|aggregate|average|sum|max|min)\b'),
       ('排序/取前', r'\b(order|sort|limit|top|highest|lowest)\b'), ('子查询/集合', r'\b(subquery|nested|union|intersect|except|exclude)\b'),
       ('投影', r'\b(select only|return only|project|output|display|select the)\b'), ('核对', r'\b(verify|ensure|check|confirm)\b')]
B = [json.loads(l) for l in open('src/experiments/e212_full_bank/bank_full.jsonl', encoding='utf-8')]
for name, S in (('首轮', [b for b in B if not b['prev_q']]), ('追问', [b for b in B if b['prev_q']])):
    occ = Counter(); first = Counter(); n_steps = []; ctx_pos = []
    for b in S:
        st = [s.strip() for s in re.split(r'\n?\s*\d+\.\s+', b.get('steps') or '') if s.strip()]
        if not st: continue
        n_steps.append(len(st)); seen = set()
        for i, s in enumerate(st):
            for c, pat in CAT:
                if re.search(pat, s.lower()):
                    seen.add(c)
                    if i == 0 and not first.get('_done' + str(id(b))): first[c] += 1; first['_done' + str(id(b))] = 1
                    if c.startswith('上下文') and i not in ctx_pos[-1:]: pass
            if re.search(CAT[0][1], s.lower()): ctx_pos.append(i + 1)
        for c in seen: occ[c] += 1
    n = len(n_steps)
    print(f'## {name}:{n} 条,平均 {sum(n_steps)/n:.1f} 步')
    print('   含该类步骤:' + ' / '.join(f'{c} {100*occ[c]/n:.0f}%' for c, _ in CAT))
    print('   第一步:' + ' / '.join(f'{c} {100*first[c]/n:.0f}%' for c, _ in CAT if first[c]))
    if ctx_pos: print(f'   上下文步骤出现位置:' + ' / '.join(f'第{p}步 {v}' for p, v in sorted(Counter(ctx_pos).items())))
ex = [b for b in B if b['prev_q'] and b.get('steps')][:3]
for b in ex: print('\n例:', b['q'], '\n', b['steps'][:500])
