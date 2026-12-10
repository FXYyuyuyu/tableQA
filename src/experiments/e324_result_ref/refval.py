#!/usr/bin/env python3
"""e324 步骤 1(零 GPU):结果指称 —— 追问句里出现上一轮 gold 执行结果中的值(用户看到答案后按值指称实体)。
统计(四个划分):触发率;触发轮里 gold 是否含该值字面(含 = 字面写法 / 不含 = 关系式引用上一轮集合);
dev 上另看投票胜者的写法与对错。值匹配：字符串单元格 ≥3 字符、词边界、大小写不敏感;数字按整词。"""
import json, os, sys, re
from collections import Counter
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train']; sys.path.insert(0, 'src/experiments/e324_result_ref')
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.data.loader import load_dialogues
from t2sql import executor


def vals(sql, db):
    e = executor.run(sql, db)
    if e.status != 'ok' or not e.rows or len(e.rows) > 20: return set()   # 只看用户能逐个看到的小结果
    out = set()
    for row in e.rows:
        for v in row:
            if v is None: continue
            s = str(v).strip().lower()
            if isinstance(v, float) and v.is_integer(): s = str(int(v))
            if (isinstance(v, str) and len(s) >= 3) or isinstance(v, (int, float)): out.add(s)
    return out


def hit(q, vs, prevq):
    ql = q.lower(); pl = prevq.lower()
    return {v for v in vs if re.search(r'(?<![\w.])' + re.escape(v) + r'(?![\w.])', ql) and not re.search(r'(?<![\w.])' + re.escape(v) + r'(?![\w.])', pl)}


def intext(h, sql):
    sl = (sql or '').lower()
    return {v for v in h if re.search(r'(?<![\w.])' + re.escape(v) + r'(?![\w.])', sl)}


def scan(ds, sp, W=None):
    c = Counter(); ex = []
    for di, d in enumerate(load_dialogues(ds, sp)):
        it = d['interaction']; db = d['database_id']
        for j in range(1, len(it)):
            c['追问'] += 1
            h = hit(it[j]['utterance'], vals(it[j - 1]['query'], db), ' '.join(x['utterance'] for x in it[:j]))
            if not h: continue
            c['触发'] += 1; lit = bool(intext(h, it[j]['query']))
            c['gold 字面' if lit else 'gold 关系式'] += 1
            if W is not None:
                w = W.get((str(di), j))
                if w:
                    wl = bool(intext(h, w['sql'])); c[f'胜者{"字面" if wl else "关系式"}·gold{"字面" if lit else "关系式"}'] += 1
                    c[f'胜者{"字面" if wl else "关系式"}·gold{"字面" if lit else "关系式"}·对'] += bool(w['ok'])
            if len(ex) < 4 and not lit: ex.append((it[j - 1]['query'], it[j]['utterance'], it[j]['query'], h))
    return c, ex


if __name__ == '__main__':
    import sel as S
    for ds, cache in (('sparc', 'cache_dev_e313b'), ('cosql', 'cache_dev_e316cfz')):
        T = json.load(open(f'src/experiments/e273_select_train/{cache}.json'))
        W = {(t['did'], t['tid']): S.select(t, prune=False, use_route=False) for t in T}
        for sp in ('train', 'dev'):
            c, ex = scan(ds, sp, W if sp == 'dev' else None)
            print(f'== {ds} {sp}: 追问 {c["追问"]} 触发 {c["触发"]} ({100*c["触发"]/c["追问"]:.1f}%) | gold 字面 {c["gold 字面"]} 关系式 {c["gold 关系式"]}')
            if sp == 'dev': print('   ', {k: v for k, v in c.items() if k.startswith('胜者')})
            if ds == 'cosql' and sp == 'train':
                for a, b, g, h in ex: print(f'   上gold {a[:110]}\n   本问 {b[:120]}  值 {h}\n   gold {g[:140]}')
