#!/usr/bin/env python3
"""e127 探针:回看式重读(look-back)—— 看到下一句追问后,重新回答上一轮,准确率能否提高?

对每个有后续轮的轮次 t-1:历史 = 该路线自身到 t-2 的回复(与原 run 完全相同),当前问题 = q_{t-1},
再附上"用户的下一句是 q_t"作为消歧上下文。与原 run 的 t-1 答案比准确率(R1/R2 修复 + test-suite)。
这是"新信息"的唯一来源:q_t 在第 t 轮时已可见,重读 t-1 不违反因果口径(t-1 的输出不改,只改 t 的历史)。"""
import argparse, json, os, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import numpy as np
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
for p in (REPO, 'src', 'src/experiments/e022_constraint_audit', 'src/experiments/e126_consensus_history'):
    sys.path.insert(0, p)
import online_pool as OP
from mtsql.common import db_path
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.pipeline.runner import _generate
from t2sql.genutil import ex_correct

HINT = {
    'none': '',
    'plain': ('\n\n(Context only: the user\'s NEXT question in this conversation will be: "{nq}". '
              'Use it only to disambiguate what THIS question asks for; answer THIS question.)'),
    'reflect': ('\n\n(Context only: the user\'s NEXT question in this conversation will be: "{nq}". '
                'A follow-up usually builds on the result of this question — which rows it returns and which '
                'columns it shows. Check that your answer to THIS question is a result the next question can '
                'naturally refer to; answer THIS question.)'),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--route', default='e115c_e055_local')
    ap.add_argument('--hint', default='plain', choices=list(HINT))
    ap.add_argument('--out', required=True)
    ap.add_argument('--urls', default='http://127.0.0.1:8017/v1,http://127.0.0.1:8018/v1')
    ap.add_argument('--workers', type=int, default=48)
    a = ap.parse_args()
    cfg = RunConfig.from_yaml(f'src/runs/{a.route}/config.yaml', run_name='_e127tmp')
    cfg.out_root = 'src/runs'
    pm = make_prompter(cfg)
    urls = a.urls.split(',')
    cls = [LLMClient(cfg.model, u, 'x', think=cfg.think, retries=6, backoff=5) for u in urls]
    T = defaultdict(dict)
    for l in open(f'src/runs/{a.route}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); T[int(t['dialog_id'])][t['turn_id']] = t
    jobs = []
    for d, tt in T.items():
        for j in sorted(tt):
            if j + 1 in tt:
                jobs.append((d, j))
    print(f'[e127] route={a.route} hint={a.hint} 重读 {len(jobs)} 轮', flush=True)

    def one(k):
        d, j = jobs[k]; tt = T[d]; db = tt[j]['db_id']
        inter = [{'utterance': tt[i]['question'], 'query': tt[i]['response']} for i in range(j)]
        inter.append({'utterance': tt[j]['question'] + HINT[a.hint].format(nq=tt[j + 1]['question'])})
        msgs = pm.build(db, inter)
        resp = _generate(cls[k % len(cls)], msgs, cfg.max_tokens)
        raw = OP.snap(structured_postprocess(resp, db_path('sparc', db, testsuite=True)), db)
        fx = OP.rep(raw, db) if raw else ''
        orig = OP.rep(tt[j]['pred_sql'] or '', db) if tt[j]['pred_sql'] else ''
        ok_new = bool(ex_correct(fx, tt[j]['gold'], db)) if fx else False
        ok_old = bool(ex_correct(orig, tt[j]['gold'], db)) if orig else False
        return dict(dialog_id=d, turn_id=j, db_id=db, question=tt[j]['question'], next_q=tt[j + 1]['question'],
                    gold=tt[j]['gold'], orig=orig, new=fx, ok_old=ok_old, ok_new=ok_new, resp=resp)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        res = list(ex.map(one, range(len(jobs))))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf-8') as f:
        for r in res: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    old = np.array([r['ok_old'] for r in res]); new = np.array([r['ok_new'] for r in res])
    first = np.array([r['turn_id'] == 0 for r in res])
    w = int((new & ~old).sum()); l = int((old & ~new).sum())
    print(f'原答案 {100*old.mean():.2f} → 回看重读 {100*new.mean():.2f}(修 {w} / 坏 {l});'
          f'首轮 {100*old[first].mean():.2f}→{100*new[first].mean():.2f},其余 {100*old[~first].mean():.2f}→{100*new[~first].mean():.2f}')
    same = np.mean([r['orig'] == r['new'] for r in res])
    print(f'SQL 逐字不变 {100*same:.1f}%')


if __name__ == '__main__':
    main()
