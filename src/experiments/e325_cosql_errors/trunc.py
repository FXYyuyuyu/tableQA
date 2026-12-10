#!/usr/bin/env python3
"""e325 步骤 3:解析器"逐词截断到可执行前缀"的作用面。parser._normalize_and_truncate 在 SQL 不合法时从尾部逐词删到能执行为止
(如 'Stark's Park' 未转义、< ALL (...) SQLite 不支持)→ 留下一个能执行但语义错的前缀，且多链同样截断 ⇒ 同错簇。另记 LEFT JOIN→JOIN 改写。
对冻结池每条链每轮：从回复中找出提交 SQL 所在行的完整 SQL,与提交 SQL 比较。"""
import json, os, sys, re
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train']
import sel as S
POOLS = {'CoSQL': ('cache_dev_e316cfz', ['e316c_e055fp_lesson', 'e316c_plan2', 'e316c_edit', 'e316c_e170fix', 'e316c_e005', 'e318c_a7ng', 'e316c_chainrw', 'e316c_compedit']),
         'SParC': ('cache_dev_e313b', ['e316r_e215d_e055fp_lessonfirst', 'e316r_e139_plan2', 'e316r_e139_edit', 'e316r_e224d_e170_fix', 'e316r_e139_e005', 'e313d_p5', 'e316r_e142_chainrw_bankv2', 'e312d_p7'])}
W = lambda s: ' '.join((s or '').replace('==', '=').replace('<>', '!=').strip().strip(';').split())


def full_sql(resp, pred):
    """回复里以提交 SQL 开头的最后一处，取到行尾 / 代码块结束。"""
    r = re.sub(r'(?is)^.*</think>', '', resp or '')
    head = ' '.join(pred.split()[:3])
    best = None
    for m in re.finditer(re.escape(pred.split()[0]) if pred else r'$^', r):
        seg = r[m.start():].split('```')[0].split('\n\n')[0]
        if W(seg).replace('LEFT JOIN', 'JOIN').replace('left join', 'join').replace('INNER JOIN', 'JOIN').startswith(head): best = seg
    return W(best) if best else None


if __name__ == '__main__':
    for ds, (cache, runs) in POOLS.items():
        T = json.load(open(f'src/experiments/e273_select_train/{cache}.json'))
        idx = {(t['did'], t['tid']): i for i, t in enumerate(T)}
        win = [S.select(t, prune=False, use_route=False) for t in T]
        c = Counter(); turns = set(); wturn = set(); ex = Counter()
        for k, r in enumerate(runs):
            for l in open(f'src/runs/{r}/traces.jsonl', encoding='utf-8'):
                t = json.loads(l); pred = W(t['pred_sql']); f = full_sql(t['response'], pred)
                c['链-轮'] += 1
                if f and 'left join' in f.lower(): c['LEFT JOIN 被改 JOIN'] += 1
                if not f: continue
                g = W(f.replace('LEFT JOIN', 'JOIN').replace('left join', 'join').replace('INNER JOIN', 'JOIN').replace('inner join', 'join'))
                if len(g) > len(pred) + 1 and g.startswith(pred):
                    c['被截断'] += 1; i = idx[(str(t['dialog_id']), t['turn_id'])]; turns.add(i)
                    tail = g[len(pred):].strip()
                    why = ('未转义撇号' if re.search(r"\w'\w", tail + pred[-20:]) else 'ALL/ANY' if re.search(r'\b(ALL|ANY|SOME)\s*\(', tail, re.I) else
                           '双引号/反引号' if '"' in tail or '`' in tail else '函数/语法:' + tail.split()[0][:12])
                    ex[why] += 1
                    if W(win[i]['sql']) == pred: wturn.add(i)
        bad = [i for i in wturn if not win[i]['ok']]
        print(f'== {ds}: {dict(c)} | 截断涉及轮 {len(turns)},胜者即截断 SQL {len(wturn)}(其中错 {len(bad)})')
        print('   截断原因:', ex.most_common(12))
