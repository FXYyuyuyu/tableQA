#!/usr/bin/env python3
"""候选级置信度(真实 token 对数概率)—— 池内最后一个未验证的轮内信号。

与既往工作的区别:e081 用的是**模型自报**的置信度(只有 90/95/100 三档,跨候选配对 AUC 0.577,
27% 完全打平);真实 logprob 当时的服务不回传。本脚本用 vLLM 的 `echo + logprobs` 取真实概率。

可比性设计:同一轮里的 6 个候选**共用同一段打分前缀**(库结构 + 历史 + 当前问题),只有末尾的
SQL 不同 ⇒ 轮内完全可比(这正是选择所需的维度)。跨轮不可比,也不需要。
打分只做前缀填充,不生成,且 6 个候选共享前缀(服务端前缀缓存命中),成本远低于重新生成。

用法: PYTHONPATH=src:. python src/experiments/e103_newpool/confidence.py [max_turns]
输出: conf.jsonl —— 每轮每候选的 {mean_logprob, sum_logprob, n_tokens}
"""
import json, os, sys, time
import numpy as np
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
import openai
from mtsql.common import bootstrap_paths
bootstrap_paths()

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = '/data/vllm/models/Qwen3.8-27B-AWQ'
BASE = 'http://localhost:8002/v1'
OUT = os.path.join(HERE, 'conf.jsonl')
ANCHOR = 'r1_labelled_lexical_27b'          # 打分前缀取锚点路线的已提交历史
os.environ.setdefault('NO_PROXY', 'localhost,127.0.0.1')
_cli = openai.OpenAI(base_url=BASE, api_key='DUMMY')

R = [json.loads(l) for l in open(os.path.join(HERE, 'cache27.jsonl'), encoding='utf-8')]
NAMES = [c['name'] for c in R[0]['cands']]

# 锚点路线的逐轮已提交 SQL —— 用于拼历史
HIST = {}
for l in open(f'src/runs/{ANCHOR}/traces.jsonl', encoding='utf-8'):
    if l.strip():
        t = json.loads(l)
        HIST[(str(t['dialog_id']), t['turn_id'])] = t

from util.prompt import PromptMaker                      # legacy: 复用建表语句渲染
from util.example import Example
from types import SimpleNamespace
Example.configuration('sparc')
_args = SimpleNamespace(dataset='sparc', api_doc=False, pf='eot', content=3, dca=False,
                        db=4, shot_per_db=4, static=16, coe=True, seed=42, gpt='x',
                        api_key='x', base_url='x', proj_conv=False, proj_conv_mode='full',
                        log_path='/tmp')
_pm = PromptMaker(_args)
_schema_cache = {}


def schema(db):
    if db not in _schema_cache:
        _schema_cache[db] = _pm.get_db_prompt(_args, db, keep_tables=None)
    return _schema_cache[db]


def prefix(rec):
    """同轮所有候选共用的打分前缀。"""
    d, j = rec['dialog_id'], rec['turn_id']
    lines = []
    for k in range(j):
        h = HIST.get((str(d), k))
        if h:
            lines.append(f'Q: {h["question"]}')
            lines.append(f'SQL: {h["pred_sql"]}')
    hist = '\n'.join(lines) if lines else '(first turn)'
    return (f'Database schema:\n{schema(rec["db_id"])}\n\n'
            f'Dialogue so far:\n{hist}\n\n'
            f'Question: {rec["question"]}\nSQL: ')


def score(args):
    """返回该轮 6 个候选的 (mean_logprob, sum_logprob, n_tokens)。"""
    rec = args
    pre = prefix(rec)
    out = []
    for c in rec['cands']:
        sql = (c['sql'] or '').strip()
        if not sql:
            out.append(None); continue
        rec_out, last = None, ''
        for attempt in range(6):            # 服务端在并发下会掐连接,必须自己重试
            try:
                r = _cli.completions.create(model=MODEL, prompt=pre + sql, max_tokens=1,
                                            echo=True, logprobs=0, temperature=0, timeout=120)
                lp = r.choices[0].logprobs
                toks, vals, offs = lp.tokens, lp.token_logprobs, lp.text_offset
                # 只取 SQL 部分:按字符偏移定位前缀结束处;末尾多生成的 1 个 token 要去掉
                start = next((i for i, o in enumerate(offs) if o >= len(pre)), len(toks))
                v = [x for x in vals[start:len(toks) - 1] if x is not None]
                rec_out = None if not v else \
                    dict(mean=float(np.mean(v)), sum=float(np.sum(v)), n=len(v))
                break
            except Exception as e:
                last = str(e)[:120]
                time.sleep(2 * (attempt + 1))
        out.append(rec_out if rec_out is not None or not last else {'err': last})
    return dict(dialog_id=rec['dialog_id'], turn_id=rec['turn_id'], conf=out)


if __name__ == '__main__':
    lim = int(sys.argv[1]) if len(sys.argv) > 1 else len(R)
    todo = R[:lim]
    print(f'打分 {len(todo)} 轮 × {len(NAMES)} 候选', flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool, open(OUT, 'w', encoding='utf-8') as f:
        for i, rec in enumerate(pool.map(score, todo), 1):
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if i % 100 == 0:
                print(f'  {i}/{len(todo)}', flush=True)
    print('写出', OUT)
