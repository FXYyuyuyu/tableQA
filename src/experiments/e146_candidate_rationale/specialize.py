#!/usr/bin/env python3
"""e146-A:候选是否"按问题类型各有所长"?在当前确定性最优池(8 条)上,按四种切分看每条候选的正确率:
 (1) gold 难度(官方 hardness)(2) 对话深度 (3) gold 承接关系(e124 定义,仅分析用,推理时不可得)
 (4) **推理时可观察**的问句表面特征(否定/最高级/计数/代词指代/新话题词)。
并算"按类型路由到该类最优候选"的上限,与数票对比。dev,描述性。"""
import json, os, re, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.getcwd()); sys.path.insert(0, 'src')
from mtsql.common import bootstrap_paths, dataset_dir; bootstrap_paths()
from eval.evaluation import Evaluator
from eval.process_sql import get_schema, Schema, get_sql
import sqlglot
from sqlglot import exp
CH = json.load(open('src/experiments/reserve_pool/chan_eval.json', encoding='utf-8'))
R = [json.loads(l) for l in open('src/experiments/e081_contrastive/cache.jsonl', encoding='utf-8')]
N = len(R)
POOL = {'e055首轮池': 'e139_e055fp', '两步规划': 'e139_plan2', '编辑式': 'e139_edit', 'e057首轮池': 'e138a_full_hist',
        'e005不展开': 'e139_e005', 'e007不展开': 'e139_e007', '链式改写v2': 'e142_chainrw_bankv2', '编辑词表': 'e137_bi_compedit'}
NM = list(POOL); K = [POOL[n] for n in NM]
ts = lambda k, t: bool(CH[k]['ts'].get(str(t), False))
S = '/tmp/claude-1008/-data-fxy-workspace-text2sql-multiturn-GPT/a298f15e-510b-4d56-90af-0f2b87b1e008/scratchpad/e112'
pred = [l.strip() for blk in open(f'{S}/pred_e142v2_X.sql', encoding='utf-8').read().split('\n\n') for l in blk.strip().split('\n') if l.strip()]
from t2sql.genutil import ex_correct
from concurrent.futures import ProcessPoolExecutor
def chk(a):
    s, g, db = a
    try: return a, bool(ex_correct(s, g, db))
    except Exception: return a, False
with ProcessPoolExecutor(max_workers=20) as ex:
    OK = dict(ex.map(chk, sorted({(pred[t], R[t]['gold'], R[t]['db_id']) for t in range(N)})))
DEP = [OK[(pred[t], R[t]['gold'], R[t]['db_id'])] for t in range(N)]
DD = dataset_dir('sparc'); EVA = Evaluator(); SCH = {}
def hardness(t):
    db = R[t]['db_id']
    if db not in SCH: SCH[db] = Schema(get_schema(os.path.join(DD, 'database', db, db + '.sqlite')))
    try: return EVA.eval_hardness(get_sql(SCH[db], R[t]['gold']))
    except Exception: return 'unk'
def rel(p, c):
    try: a, b = sqlglot.parse_one(p, read='sqlite'), sqlglot.parse_one(c, read='sqlite')
    except Exception: return '无法解析'
    ta = {x.name.lower() for x in a.find_all(exp.Table)}; tb = {x.name.lower() for x in b.find_all(exp.Table)}
    if ta != tb: return '换表/新话题'
    f = lambda z: frozenset(x.sql().lower() for x in (z.args['where'].this.flatten() if z.args.get('where') and isinstance(z.args['where'].this, exp.And) else ([z.args['where'].this] if z.args.get('where') else [])))
    sa = tuple(sorted(e.sql().lower() for e in (a.args.get('expressions') or []))); sb = tuple(sorted(e.sql().lower() for e in (b.args.get('expressions') or [])))
    if sa == sb and f(a) < f(b): return '加条件'
    if sa == sb and f(a) != f(b): return '换/去条件'
    if f(a) == f(b) and sa != sb: return '换投影'
    if bool(b.args.get('order')) != bool(a.args.get('order')) or bool(b.args.get('group')) != bool(a.args.get('group')): return '加排序/分组'
    return '多处同时改'
def surface(q):
    q = q.lower(); tags = []
    if re.search(r"\b(not|never|without|except|no )\b", ' ' + q + ' '): tags.append('否定')
    if re.search(r'\b(most|least|highest|lowest|largest|smallest|max|min|top|best|oldest|youngest)\b', q): tags.append('最高级')
    if re.search(r'\bhow many\b|\bnumber of\b|\bcount\b', q): tags.append('计数')
    if re.search(r'\b(them|those|these|they|their|its|it|that one|this one|which one)\b', q): tags.append('指代')
    if re.search(r'\b(average|avg|sum|total)\b', q): tags.append('平均/求和')
    return tags or ['无特征词']
TYPES = defaultdict(lambda: defaultdict(list))
for t in range(N):
    TYPES['难度'][hardness(t)].append(t)
    TYPES['深度'][('首轮', '轮1', '轮2', '轮3+')[min(R[t]['turn_id'], 3)]].append(t)
    if R[t]['turn_id'] > 0: TYPES['gold承接关系(仅分析)'][rel(R[t-1]['gold'], R[t]['gold'])].append(t)
    for tag in surface(R[t]['question']): TYPES['问句表面特征(推理时可得)'][tag].append(t)
for dim, groups in TYPES.items():
    print(f'\n######## 按{dim}')
    print(f'{"类型":<12}{"轮数":>5}' + ''.join(f'{n[:5]:>8}' for n in NM) + f'{"部署":>8}{"最优者":>12}{"最优−部署":>9}')
    route_gain = 0; route_n = 0
    for g, idx in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(idx) < 25: continue
        acc = [100 * sum(ts(k, t) for t in idx) / len(idx) for k in K]
        dep = 100 * sum(DEP[t] for t in idx) / len(idx)
        b = max(range(len(K)), key=lambda i: acc[i])
        print(f'{g:<12}{len(idx):>5}' + ''.join(f'{a:>8.1f}' for a in acc) + f'{dep:>8.1f}{NM[b]:>12}{acc[b]-dep:>+9.1f}')
print('\n注:"部署"=当前最优完整栈的提交;"最优者"=该类型下单链最强的候选。')
