#!/usr/bin/env python3
"""27B 各池的逐轮 × 逐候选缓存 —— 与 e081 旧池缓存同口径。

对 1203 轮的每一轮,记录池内每条路线的:
  - 经确定性修复(R1 连接 + R2 取值)后的 SQL,与部署栈完全一致
  - 官方 test-suite 正确性
  - 执行结果:状态 / 行数 / 列数 / 列名,以及 rhash = 排序后行集的哈希
    簇签名(与部署一致):非空 = (排序后行集, 列数) → ('ROWS', rhash, n_cols);空 = ((), 列名)
用法: python build_cache_27b.py {new|old|gen2}
纯离线,CPU。
"""
import hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'src'))
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e022_constraint_audit'))
from t2sql import executor
from t2sql.genutil import ex_correct
_saved = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _saved

POOLS = {
    # 重组池:四轴正交化的 6 条推理路线
    'new': ([('标注行·用词类比', 'r1_labelled_lexical_27b'),
             ('骨架优先·语义类比', 'r2_skeleton_semantic_27b'),
             ('计划分解·状态历史', 'r3_plan_state_27b'),
             ('结构蓝图·同型类比', 'r4_blueprint_iso_27b'),
             ('执行反馈重推', 'r5_execfeedback_27b'),
             ('不展开·仅问句', 'r6_nothink_nlonly_27b')],
            'src/experiments/e103_newpool/cache27.jsonl'),
    # 旧池的同规模对照(去掉两个只改检索条数的候选),同一 27B 基座 —— 用于把收益拆成"模型" vs "重组"
    # 主候选 e055 与 r1 配置等价(差异仅为显式写出的默认值),直接复用 r1 的运行结果
    'old': ([('检索k6(主)', 'r1_labelled_lexical_27b'),
             ('检索k6-向量', 'e057_retr_embed_27b'),
             ('无think-结构化', 'e005_full_qwen_27b'),
             ('无think-多重性', 'e007_mult_qwen_27b'),
             ('检索k2-同构', 'e020_think_iso_retrieval_27b'),
             ('仅问句历史', 'e043_nlonly_27b')],
            'src/experiments/e103_newpool/cache27_old.jsonl'),
    # 第二批:非"分析后生成"的生成范式(mtsql/gen/paradigms.py)
    'gen2': ([('锚定执行反馈', 'r7_evidence_27b'),
              ('模式链接前置', 'r8_schemalink_27b'),
              ('两步规划→SQL', 'r9_plan2_27b'),
              ('问题展开', 'r10_rewrite_27b'),
              ('编辑式生成', 'r11_edit_27b')],
             'src/experiments/e103_newpool/cache27_gen2.jsonl'),
    # 模式链接前置的归因:只剪枝子图、不附链接提示
    'r8b': ([('模式链接前置·只剪枝', 'r8b_linkprune_27b')],
            'src/experiments/e103_newpool/cache27_r8b.jsonl'),
}
_which = sys.argv[1] if len(sys.argv) > 1 else 'new'
ROUTES, OUT = POOLS[_which]
_SCH = load_schema('sparc'); _TSUP = train_join_support('sparc', _SCH); _FSUP = {}


def repair(sql, db):
    if db not in _FSUP:
        _FSUP[db] = full_support(db, _SCH[db], _TSUP)
    s1, _, _ = repair_join(sql, _SCH[db], _FSUP[db])
    if s1: sql = s1
    s2, _, _ = repair_value(sql, os.path.join('data', 'sparc', 'database', db, db + '.sqlite'))
    return s2 or sql


def load(run):
    d = {}
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        if l.strip():
            t = json.loads(l); d[(str(t['dialog_id']), t['turn_id'])] = t
    return d


_RUNS = None


def _init():
    global _RUNS
    _RUNS = {nm: load(run) for nm, run in ROUTES}


def work(k):
    m = _RUNS[ROUTES[0][0]][k]
    db, gold = m['db_id'], m['gold']
    rec = {'dialog_id': k[0], 'turn_id': k[1], 'db_id': db, 'gold': gold,
           'question': m.get('question', ''), 'cands': []}
    for nm, _ in ROUTES:
        t = _RUNS[nm].get(k)
        raw = (t or {}).get('pred_sql', '') or ''
        try:
            sql = repair(raw, db) if raw else ''
        except Exception:
            sql = raw
        ex = executor.run(sql or '', db)
        ok = (ex.status == 'ok')
        rec['cands'].append({
            'name': nm, 'raw': raw, 'sql': sql, 'repaired': bool(raw) and sql != raw,
            'ts': bool(ex_correct(sql, gold, db)) if sql else False,
            'status': ex.status, 'n_rows': ex.n_rows if ok else 0,
            'n_cols': len(ex.columns) if ok else 0,
            'cols': [str(c).lower() for c in ex.columns] if ok else None,
            'rhash': hashlib.sha1(repr(tuple(sorted(ex.rows))).encode('utf-8')).hexdigest()[:16] if ok else None,
        })
    rec['oracle_ok'] = any(c['ts'] for c in rec['cands'])
    return rec


if __name__ == '__main__':
    _init()
    keys = sorted(_RUNS[ROUTES[0][0]], key=lambda k: (int(k[0]), k[1]))
    print(f'[{_which}] {len(keys)} 轮 × {len(ROUTES)} 条路线', flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with ProcessPoolExecutor(max_workers=20, initializer=_init) as pool, \
            open(OUT, 'w', encoding='utf-8') as f:
        for i, rec in enumerate(pool.map(work, keys, chunksize=8), 1):
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if i % 200 == 0:
                print(f'  {i}/{len(keys)}', flush=True)
    print('写出', OUT)
