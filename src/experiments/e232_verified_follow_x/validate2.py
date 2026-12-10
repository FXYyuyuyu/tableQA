#!/usr/bin/env python3
"""e232 扩大验证后的追问经验(e230 的放大版;用户:先找单链有效的多轮机制)。
样本 = train 全量运行(e212)的全部追问失败(e226 已反思,不做上下文 / 噪声预筛,交给验证)。每条失败三种角度的规则:
  R1 上下文关系规则(e226 RULE);R2 答前引导(回答前应怎样想才能写对);R3 自查(写完草稿后应检查什么)。
  rules    :生成 R2 / R3
  selftest :三条规则分别注入来源失败轮重生成 → 是否修好
  transfer :对每条失败,取部署时会检索到它的他库追问轮(全 1434 条索引上 e226 打分 top-3 含它)最多 8 轮,
             把该失败所有修好自身的规则分别注入同一组邻居(配对比较)→ 改对 / 改错
  finalize :每条失败保留迁移净值最高的规则(净 > 0 入库);写 bank_idx.jsonl(检索索引)与 keep.jsonl(入库规则)"""
import json, os, re, sys, random
from collections import defaultdict
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e230_verified_follow']
import validate as V                                   # e230:gen / correct / T / LLMS / PR / run
import mtsql.gen.structured as S

E = 'src/experiments/e232_verified_follow_x'; os.makedirs(f'{E}/out', exist_ok=True)
SRC = 'src/experiments/e226_follow_reflect/bank_final.jsonl'
SYS = {
    'R2': ('A text-to-SQL system answered a FOLLOW-UP question of a multi-turn conversation wrongly. Write the guidance you would give the system '
           'BEFORE it answers such follow-ups, so that it writes the correct query: how to read the follow-up against the previous query, '
           'what to keep from the previous query and what to change, and which words of the follow-up signal this. Make it general for other '
           'databases; do not mention table, column or value names of this database. Output one line: RULE: <guidance, at most 3 sentences>'),
    'R3': ('A text-to-SQL system answered a FOLLOW-UP question of a multi-turn conversation wrongly. Write a short self-check the system should '
           'apply to its draft query for such follow-ups before finalizing it (what to compare between the draft, the previous query and the '
           'follow-up wording), so that the check would have caught this mistake. Make it general for other databases; do not mention table, '
           'column or value names of this database. Output one line: RULE: <self-check, at most 3 sentences>')}


def items():
    out = {}
    for l in open(SRC, encoding='utf-8'):
        x = json.loads(l); k = (x['key'][0], int(x['key'][1]))
        if k in V.T and x.get('cue') is not None: out[f'{k[0]}|{k[1]}'] = x
    return out


def main():
    mode = sys.argv[1]; X = items()
    if mode == 'rules':
        def f(i, job):
            fid, var = job[1]; x = X[fid]; k = (x['key'][0], int(x['key'][1]))
            ctx = '\n'.join(f'Q{j + 1}: {V.T[(k[0], j)]["question"]}\nCorrect SQL: {V.T[(k[0], j)]["gold"]}' for j in range(k[1]))
            user = (f'Database schema:\n{V.PR._pm.get_db_prompt(V.PR._args, x["db"])}\n\nConversation so far:\n{ctx}\n\nFollow-up: {x["q"]}\n\n'
                    f'Wrong SQL: {x["wrong"]}\n\nCorrect SQL: {x["gold"]}')
            try: r = V.LLMS[i % 2].chat([{'role': 'system', 'content': SYS[var]}, {'role': 'user', 'content': user}], max_tokens=4000, think=True)
            except Exception: r = ''
            m = re.search(r'(?im)^\s*RULE\s*:\s*(.+)$', re.sub(r'(?s)^.*</think>', '', r or ''))
            return dict(id=job[0], fid=fid, var=var, rule=m.group(1).strip() if m else '')
        V.run(f'{E}/out/rules.jsonl', [(f'{fid}#{v}', (fid, v)) for fid in X for v in ('R2', 'R3')], f)
    elif mode == 'selftest':
        RU = {json.loads(l)['id']: json.loads(l) for l in open(f'{E}/out/rules.jsonl')}
        jobs = []
        for fid, x in X.items():
            if x.get('rule'): jobs.append((f'{fid}#R1', (fid, x['rule'])))
            for v in ('R2', 'R3'):
                r = RU.get(f'{fid}#{v}')
                if r and r['rule']: jobs.append((f'{fid}#{v}', (fid, r['rule'])))
        def f(i, job):
            fid, rule = job[1]; x = X[fid]; k = (x['key'][0], int(x['key'][1])); sql, _ = V.gen(k, V.block(x, rule), i)
            return dict(id=job[0], fid=fid, rule=rule, ok=V.correct(sql, k))
        V.run(f'{E}/out/selftest.jsonl', jobs, f)
    elif mode == 'transfer':
        ST = [json.loads(l) for l in open(f'{E}/out/selftest.jsonl')]
        good = defaultdict(list)
        for r in ST:
            if r['ok']: good[r['fid']].append((r['id'], r['rule']))
        print(f'自测:{len(ST)} 条规则,修好 {sum(r["ok"] for r in ST)};至少一条修好的失败 {len(good)} / {len(X)}', flush=True)
        write_index(X)
        S._CB.pop(f'{E}/bank_idx.jsonl', None); S._ctx_lesson_block(f'{E}/bank_idx.jsonl', '', '', '', '', 1)
        pool = S._CB[f'{E}/bank_idx.jsonl']
        tok = lambda s: set(re.findall(r'[a-z0-9]+', (s or '').lower())); jac = lambda a, b: len(a & b) / max(len(a | b), 1)
        retr = defaultdict(list)
        for k, t in V.T.items():
            if k[1] == 0: continue
            pq = V.T[(k[0], k[1] - 1)]['question']; key, qt, sh = tok(pq + ' ' + t['question']), tok(t['question']), S._shape(V.T[(k[0], k[1] - 1)]['pred_sql'])
            def score(x):
                s = jac(key, x['_t']) + 0.5 * jac(qt, x['_c'])
                if sh and x['_s']: s += 0.3 * sum(a == b for a, b in zip(sh, x['_s'])) / len(sh)
                return s
            for x in sorted((x for x in pool if x['db'] != t['db_id']), key=lambda x: -score(x))[:3]: retr[f'{x["key"][0]}|{x["key"][1]}'].append(k)
        rng = random.Random(0); jobs = []
        for fid, rules in good.items():
            nb = rng.sample(retr.get(fid, []), min(8, len(retr.get(fid, []))))
            for rid, rule in rules:
                for u in nb: jobs.append((f'{rid}@{u[0]}|{u[1]}', (fid, rid, rule, u)))
        print(f'迁移检验 {len(jobs)} 次', flush=True)
        def f(n, job):
            fid, rid, rule, u = job[1]; x = X[fid]; sql, _ = V.gen(u, V.block(x, rule), n)
            return dict(id=job[0], fid=fid, rid=rid, base=V.correct(V.T[u]['pred_sql'] or '', u), ok=V.correct(sql, u))
        V.run(f'{E}/out/transfer.jsonl', jobs, f)
    elif mode == 'finalize':
        ST = {json.loads(l)['id']: json.loads(l) for l in open(f'{E}/out/selftest.jsonl')}
        agg = defaultdict(lambda: [0, 0, 0])
        for l in open(f'{E}/out/transfer.jsonl'):
            r = json.loads(l); s = agg[r['rid']]; s[0] += 1; s[1] += (r['ok'] and not r['base']); s[2] += (r['base'] and not r['ok'])
        best = {}
        for rid, s in agg.items():
            fid = rid.split('#')[0]; net = s[1] - s[2]
            if net > 0 and (fid not in best or net > best[fid][1]): best[fid] = (rid, net, s)
        with open(f'{E}/keep.jsonl', 'w', encoding='utf-8') as f:
            for fid, (rid, net, s) in best.items():
                x = X[fid]; f.write(json.dumps(dict(key=x['key'], rule=ST[rid]['rule'], var=rid.split('#')[1], net=net, n=s[0], fix=s[1], brk=s[2]), ensure_ascii=False) + '\n')
        tot = [sum(s[i] for s in agg.values()) for i in range(3)]
        from collections import Counter
        print(f'迁移 {len(agg)} 条规则 {tot[0]} 次:改对 {tot[1]} / 改错 {tot[2]};入库 {len(best)} 条(按角度 {Counter(v[0].split("#")[1] for v in best.values())})')
        for var in ('R1', 'R2', 'R3'):
            ss = [s for rid, s in agg.items() if rid.endswith('#' + var)]
            print(f'   {var}:{len(ss)} 条 {sum(s[0] for s in ss)} 次 改对 {sum(s[1] for s in ss)} / 改错 {sum(s[2] for s in ss)}')


def write_index(X):
    """检索索引:全部 train 全量失败(去掉 e226 的上下文 / 噪声过滤,检索只用问句 / 线索 / 上一轮结构)。"""
    with open(f'{E}/bank_idx.jsonl', 'w', encoding='utf-8') as f:
        for fid, x in X.items():
            y = dict(x); y['rule'] = y.get('rule') or '(none)'; y['noise'] = ''; y['ctx_ast'] = 'ctx'
            f.write(json.dumps(y, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
