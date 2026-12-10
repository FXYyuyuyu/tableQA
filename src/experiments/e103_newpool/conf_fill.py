#!/usr/bin/env python3
"""补齐 conf.jsonl 中缺失的打分。

缺失是**系统性偏向长上下文轮次**的(缺失轮前缀中位 2253 字符 vs 成功轮 1397),
若不补齐,置信度的判别力只在"短上下文、早期轮"的子集上测得,结论不可用。
串行 + 长退避重跑缺口,避免并发下被服务端掐连接。
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('NO_PROXY', 'localhost,127.0.0.1')
import confidence as CF                       # 复用同一套前缀构造与客户端

HERE = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(HERE, 'conf.jsonl')
R = {(r['dialog_id'], r['turn_id']): r
     for r in (json.loads(l) for l in open(f'{HERE}/cache27.jsonl', encoding='utf-8'))}
rows = [json.loads(l) for l in open(PATH, encoding='utf-8')]


def score_one(pre, sql, tries=10):
    for a in range(tries):
        try:
            r = CF._cli.completions.create(model=CF.MODEL, prompt=pre + sql, max_tokens=1,
                                           echo=True, logprobs=0, temperature=0, timeout=300)
            lp = r.choices[0].logprobs
            toks, vals, offs = lp.tokens, lp.token_logprobs, lp.text_offset
            start = next((i for i, o in enumerate(offs) if o >= len(pre)), len(toks))
            v = [x for x in vals[start:len(toks) - 1] if x is not None]
            return None if not v else dict(mean=float(np.mean(v)), sum=float(np.sum(v)), n=len(v))
        except Exception:
            time.sleep(3 * (a + 1))
    return {'err': 'failed after retries'}


need = sum(1 for row in rows for x in row['conf'] if isinstance(x, dict) and 'err' in x)
print(f'待补 {need} 个候选打分(串行,长退避)', flush=True)
done = 0
for row in rows:
    rec = R[(row['dialog_id'], row['turn_id'])]
    pre = None
    for i, x in enumerate(row['conf']):
        if not (isinstance(x, dict) and 'err' in x):
            continue
        if pre is None:
            pre = CF.prefix(rec)
        sql = (rec['cands'][i]['sql'] or '').strip()
        row['conf'][i] = None if not sql else score_one(pre, sql)
        done += 1
        if done % 100 == 0:
            print(f'  {done}/{need}', flush=True)
            with open(PATH, 'w', encoding='utf-8') as f:     # 边补边存,避免前功尽弃
                for r2 in rows:
                    f.write(json.dumps(r2, ensure_ascii=False) + '\n')
with open(PATH, 'w', encoding='utf-8') as f:
    for r2 in rows:
        f.write(json.dumps(r2, ensure_ascii=False) + '\n')
ok = sum(1 for row in rows for x in row['conf'] if isinstance(x, dict) and 'mean' in x)
full = sum(1 for row in rows
           if all(isinstance(x, dict) and 'mean' in x for x in row['conf']))
print(f'完成:候选级成功 {ok}/{6*len(rows)};六个全有分的轮次 {full}/{len(rows)} = '
      f'{100*full/len(rows):.1f}%')
