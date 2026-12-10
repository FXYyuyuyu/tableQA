#!/usr/bin/env python3
"""e184:按轮同步的池运行器 + 门控推广到全部 8 条链(用户:把 A7 门控逻辑推广)。

每段对话、每一轮 t:
  1. 对每条链 c 计算门控:c 的第 t−1 轮答案(原库执行结果签名)与其余 7 条链一致的条数 ≥ θ → 锚定(原样);否则独立模式
     (本轮不给此前各轮答案,保留问句历史与检索示例;各类链的独立模式见 runner._run_turn / structured / paradigms)。
  2. 若链 c 至今未偏离原运行、且本轮锚定 → 直接复用原运行第 t 轮的输出(确定性引擎下与重新生成逐字相同);
     否则调用模型生成,并标记 c 已偏离(其后各轮一律生成)。
输出:每条链一个新运行目录(标准 traces.jsonl,可直接做通道评测),trace 中记 independent / gate_agree / replayed。
用法:python sync_run.py <split> <θ> [--check N]   (--check:只对前 N 段对话做"重新生成 = 原运行"核对,不写结果)"""
import argparse, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src']
from mtsql.common import bootstrap_paths, db_path; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
from mtsql.llm.client import LLMClient
from mtsql.data.loader import load_dialogues
from mtsql.state.dialogue import DialogueState
from mtsql.state import sql_state as sql_state_mod
from mtsql.pipeline.runner import _run_turn
from mtsql.pipeline.trace import TraceWriter
from mtsql.execution import executor

POOL = {'dev': ['e139_e055fp', 'e139_plan2', 'e139_edit', 'e170d_shapefirst_vhfollow',
                'e139_e005', 'e139_e007', 'e142_chainrw_bankv2', 'e137_bi_compedit'],
        'train': ['e147_e055fp', 'e147_plan2', 'e147_edit', 'e170_shapefirst_vhfollow',
                  'e147_e005', 'e147_e007', 'e147_chainrw_v2', 'e147_compedit']}
_SIGC = {}
_SIGL = threading.Lock()


def sig(sql, db, dataset):
    key = (db, sql)
    with _SIGL:
        if key in _SIGC: return _SIGC[key]
    r = executor.run(sql or '', db_path(dataset, db))
    if r.status != 'ok': v = None
    elif not r.rows: v = ()
    else:
        cols = sorted(zip(*r.rows), key=lambda c: sorted(map(repr, c)))
        v = tuple(sorted(map(repr, zip(*cols))))
    with _SIGL: _SIGC[key] = v
    return v


_REP = {}
def self_gate(sql, db, dataset):
    """e186 去耦合门控:只看本链上一轮自身信号——执行报错 / 结果为空 / 会被 R1R2 修复改动。返回 True = 进入独立模式。"""
    return bool(self_check(sql, db, dataset)[0])


_FB_HEAD = 'Note on your previous answer - the SQL written for the previous question was:\n{sql}\n'
_FB = {'error': 'Running it on the database failed with this error: {d}\nCorrect it as needed when answering this question.\n\n',
       'empty': ('Running it on the database returned no rows. If the previous question should have an answer, find what is wrong '
                 'in it (for example a value written differently in the database, a wrong join or a wrong condition) and correct it '
                 'when answering this question; if no rows is genuinely the right answer, keep it.\n\n'),
       'repair': ('A check against the database suggests that a join or a value in it does not match the data; a checked version is:\n'
                  '{d}\nUse the checked version if it still answers the previous question.\n\n')}


def fb_note(sql, db, dataset):
    """e188:去耦合门控开火时不撤锚点,而把"上一轮 SQL + 执行结果(报错信息 / 无行 / 修复建议)"作为反馈给本轮(用户第 4 点)。"""
    kind, d = self_check(sql, db, dataset)
    return (_FB_HEAD.format(sql=sql) + _FB[kind].format(d=d)) if kind else ''


def self_check(sql, db, dataset):
    """返回 (信号, 细节):('error', 报错信息) / ('empty', '') / ('repair', 修复后 SQL) / ('', '')。"""
    r = executor.run(sql or '', db_path(dataset, db))
    if r.status != 'ok': return 'error', (r.error or '')[:200]
    if not r.rows: return 'empty', ''
    if 'f' not in _REP:
        sys.path.insert(0, 'src/experiments/e022_constraint_audit')
        _sv = sys.argv; sys.argv = ['repair.py']
        from repair import repair_join, repair_value, full_support, train_join_support
        from audit import load_schema
        sys.argv = _sv
        sch = load_schema(dataset)
        _REP.update(f=(repair_join, repair_value, full_support, sch, train_join_support(dataset, sch)), fs={})
    repair_join, repair_value, full_support, sch, tsup = _REP['f']
    if db not in _REP['fs']: _REP['fs'][db] = full_support(db, sch[db], tsup)
    try:
        s1, _, _ = repair_join(sql, sch[db], _REP['fs'][db]); s = s1 or sql
        s2, _, _ = repair_value(s, os.path.join('data', dataset, 'database', db, db + '.sqlite')); s = s2 or s
    except Exception:
        return '', ''
    return ('repair', s) if ' '.join(s.split()).lower() != ' '.join((sql or '').split()).lower() else ('', '')


def load_orig(run):
    d = {}
    if not os.path.exists(f'src/runs/{run}/traces.jsonl'): return d    # e256:新模型无原始轨迹(配合 --force 全链生成)
    for l in open(f'src/runs/{run}/traces.jsonl', encoding='utf-8'):
        t = json.loads(l); d[(str(t['dialog_id']), int(t['turn_id']))] = t
    return d


def setup(split):
    chains = []
    for run in POOL[split]:
        cfg = RunConfig.from_yaml(f'src/runs/{run}/config.yaml')          # e289:SYNC_BASE_URL 可把全部链指向另一台同构服务
        chains.append(dict(run=run, cfg=cfg, prompter=make_prompter(cfg),
                           llm=LLMClient(cfg.model, os.environ.get('SYNC_BASE_URL') or cfg.base_url, cfg.api_key, think=getattr(cfg, 'think', False)),
                           orig=load_orig(run)))
    cfg0 = chains[0]['cfg']
    dlgs = load_dialogues(cfg0.dataset, split)
    if getattr(cfg0, 'dialog_ids', ''):
        ids = json.load(open(cfg0.dialog_ids)); dlgs = [dlgs[i] for i in ids]
    return chains, dlgs


def gen_turn(ch, state, i, dlg, j, independent, fb=''):
    from mtsql.planning import transition as _tr
    cfg = ch['cfg']
    _tr._TLS.exclude_db = dlg['database_id'] if getattr(cfg, 'retrieval_exclude_same_db', False) else None
    _rp = getattr(cfg, 'retrieval_partition', '')                                            # e272:同 runner,按组检索
    _tr._TLS.partition = tuple(int(x) for x in _rp.split('/')) if _rp else None
    state._fb_note = fb                                  # e188:只在本轮生效
    try:
        return _run_turn(cfg, ch['llm'], ch['prompter'], state, i, dlg, j, independent=independent)
    finally:
        state._fb_note = ''


def replay(state, t, j):
    st = sql_state_mod.extract(t['pred_sql'])
    state.commit(j, t['question'], t['pred_sql'], t['response'], st)
    return dict(t, replayed=True)


def run_dialog(chains, i, dlg, theta, pool_ex, gate='pool', mode='full'):
    did, db = str(i), dlg['database_id']
    ds = chains[0]['cfg'].dataset
    n = len(chains)
    states = [DialogueState(dialog_id=did, db_id=db) for _ in range(n)]
    dev_ = [False] * n
    out = [[] for _ in range(n)]
    for j in range(len(dlg['interaction'])):
        fb = [''] * n
        if j == 0:
            indep = [False] * n; agree = [None] * n
        elif gate == 'flag':                             # e188:开火 = 去耦合门控同一信号;不撤锚点,给反馈
            agree = [None] * n
            fb = [fb_note(states[c].commits[-1].pred_sql, db, ds) for c in range(n)]
            indep = [False] * n
        elif gate == 'self':
            agree = [None] * n
            indep = [self_gate(states[c].commits[-1].pred_sql, db, ds) for c in range(n)]
        else:
            sigs = [sig(states[c].commits[-1].pred_sql, db, ds) for c in range(n)]
            agree = [sum(sigs[c] is not None and sigs[m] == sigs[c] for m in range(n) if m != c) for c in range(n)]
            indep = [a < theta for a in agree]
        if mode == 'sqlonly':                            # e196:编辑式不门控;关门 = 只撤上一轮 SQL
            indep = [('sql' if x and getattr(chains[c]['cfg'], 'gen_mode', '') != 'edit' else False) for c, x in enumerate(indep)]
        todo = [c for c in range(n) if dev_[c] or indep[c] or fb[c]]
        for c in range(n):
            if c not in todo:
                out[c].append(dict(replay(states[c], chains[c]['orig'][(did, j)], j), independent=False, gate_agree=agree[c]))
        res = dict(zip(todo, pool_ex.map(lambda c: gen_turn(chains[c], states[c], i, dlg, j, indep[c], fb[c]), todo))) if todo else {}
        for c in todo:
            t = res[c]; t['gate_agree'] = agree[c]; t['replayed'] = False
            if gate == 'flag': t['independent'] = bool(fb[c]); t['fb'] = fb[c]   # 诊断沿用 independent 字段 = 本轮开火
            out[c].append(t); dev_[c] = True
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('split'); ap.add_argument('theta', type=int)
    ap.add_argument('--check', type=int, default=0); ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--gate', default='pool', choices=['pool', 'self', 'flag'])
    ap.add_argument('--mode', default='full', choices=['full', 'sqlonly'])   # e196:sqlonly = 关门时只撤上一轮 SQL;编辑式不门控
    A = ap.parse_args()
    chains, dlgs = setup(A.split)
    if A.check:                              # 核对:锚定重新生成 = 原运行(确定性 + 抽取 _run_turn 未改变行为);8 条链并行
        def chk(ch):
            same = tot = 0
            for i in range(A.check):
                dlg = dlgs[i]; st = DialogueState(dialog_id=str(i), db_id=dlg['database_id'])
                for j in range(len(dlg['interaction'])):
                    t = gen_turn(ch, st, i, dlg, j, False); o = ch['orig'][(str(i), j)]
                    tot += 1; same += (t['pred_sql'] == o['pred_sql'] and t['response'] == o['response'])
            return ch['run'], same, tot
        with ThreadPoolExecutor(max_workers=len(chains)) as ex:
            for run_, same, tot in ex.map(chk, chains):
                print(f'  {run_:<28} 逐字相同 {same}/{tot}', flush=True)
        return
    tag = 'e184d' if A.split == 'dev' else 'e184'
    writers = []
    for ch in chains:
        rd = f'src/runs/{tag}_g{A.theta}_{ch["run"]}' if A.gate == 'pool' else f'src/runs/{tag}_{A.gate}_{ch["run"]}'
        if A.mode == 'sqlonly': rd = rd.replace(f'src/runs/{tag}_', f'src/runs/{tag}_sq')
        os.makedirs(rd, exist_ok=True)
        ch['cfg'].run_name = os.path.basename(rd)
        writers.append(TraceWriter(rd))
    todo = [i for i in range(len(dlgs)) if not all(w.is_done(str(i)) for w in writers)]
    print(f'{A.split} θ={A.theta}:待跑 {len(todo)} / {len(dlgs)} 段', flush=True)
    stats = dict(gen=0, rep=0, ind=0); lk = threading.Lock()
    inner = ThreadPoolExecutor(max_workers=8 * A.workers)

    def one(i):
        out = run_dialog(chains, i, dlgs[i], A.theta, inner, A.gate, A.mode)
        for c, w in enumerate(writers):
            if w.is_done(str(i)): continue
            for t in out[c]: w.write_turn(t)
            w.finish_dialog(str(i), out[c])
        with lk:
            for c in range(len(chains)):
                for t in out[c]:
                    stats['rep' if t['replayed'] else 'gen'] += 1; stats['ind'] += bool(t.get('independent'))
        return i

    done = 0
    with ThreadPoolExecutor(max_workers=A.workers) as ex:
        for _ in ex.map(one, todo):
            done += 1
            if done % 20 == 0: print(f'  {done}/{len(todo)} 段;复用 {stats["rep"]} / 生成 {stats["gen"]} / 独立模式 {stats["ind"]}', flush=True)
    print(f'全部完成:复用 {stats["rep"]} / 生成 {stats["gen"]} / 独立模式 {stats["ind"]}', flush=True)


if __name__ == '__main__':
    main()
