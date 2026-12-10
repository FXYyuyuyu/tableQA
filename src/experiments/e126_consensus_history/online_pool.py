#!/usr/bin/env python3
"""e126 共识历史池(在线):每一轮 8 条路线并行生成 → R1/R2 修复 → 执行签名投票(收空版 A 口径)
→ 把**池选中的 SQL** 作为各路线下一轮的历史,而不是各路线自己的上一轮输出。

动机(offline_estimate.py,当前环境 8 条本地路线,781 个追问轮):
  路线自身历史错、池历史对的"路线-轮" 488 条,路线在这些轮上仅 35.0% 正确(两者都对时 71.5%);
  反向(自身对、池错)仅 135 条。现部署里每条路线只看自己的历史,池在第 t 轮的更正从不回流到第 t+1 轮。

历史携带(--carry):
  adopt  路线自己的答案落在胜出簇(执行签名相同)时沿用它自己的结构化回复;否则换成胜出路线的回复,
         SQL 行替换为修复后的提交 SQL(默认)
  winner 所有路线一律携带胜出路线的回复
--share all|half:half = 只有前 4 条检索路线用共识历史,其余保持自己的历史(去相关对照)。
NL 路线(history_mode=nl_only)本来不看历史 SQL,两种模式下行为相同。
因果口径:只用模型自身预测与执行结果,gold 不进入生成。
"""
import argparse, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'
os.chdir(REPO)
for p in (REPO, 'src', 'src/experiments/e022_constraint_audit', 'src/experiments/e126_consensus_history'):
    sys.path.insert(0, p)
from mtsql.common import bootstrap_paths, db_path
bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.data.loader import load_dialogues
from mtsql.gen.prompt import make_prompter
from mtsql.gen.parser import structured_postprocess
from mtsql.llm.client import LLMClient
from mtsql.pipeline.runner import _generate
from mtsql.schema.value_index import build_value_map, snap_literals
_sv = sys.argv; sys.argv = ['repair.py']
from repair import repair_join, repair_value, full_support, train_join_support  # noqa
from audit import load_schema  # noqa
sys.argv = _sv
from poolsel import select, exq

ROUTES = ['e115c_e055_local', 'e115g_e054_local', 'e115h_e056_local', 'e115i_e057_local',
          'e121b_e020_local', 'e121e_nl_local', 'e121c_e005_local', 'e121d_e007_local']
SCH = load_schema('sparc'); TSUP = train_join_support('sparc', SCH); FS = {}
_lock = threading.Lock()


def rep(sql, db):
    with _lock:
        if db not in FS: FS[db] = full_support(db, SCH[db], TSUP)
    try:
        s1, _, _ = repair_join(sql, SCH[db], FS[db])
        if s1: sql = s1
        s2, _, _ = repair_value(sql, db_path('sparc', db))
        return s2 or sql
    except Exception:
        return sql


_VM = {}
def snap(sql, db):
    with _lock:
        if db not in _VM: _VM[db] = build_value_map(db_path('sparc', db))
    try: return snap_literals(sql, _VM[db]) or sql
    except Exception: return sql


def with_sql(resp, sql):
    """把回复里最后一个 'SQL:' 行换成提交 SQL(与 runner 的 history_repair 同法)。"""
    ms = list(re.finditer(r'(?im)^\s*SQL\s*:\s*.*$', resp or ''))
    if ms:
        m = ms[-1]; return resp[:m.start()] + 'SQL: ' + sql + resp[m.end():]
    return (resp or '') + '\nSQL: ' + sql


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--carry', default='adopt', choices=['adopt', 'winner'])
    ap.add_argument('--share', default='all', choices=['all', 'half', 'none'])
    ap.add_argument('--urls', default='http://127.0.0.1:8017/v1,http://127.0.0.1:8018/v1')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--max-dialogs', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, 'args.json'), 'w'), indent=1)
    cfgs = [RunConfig.from_yaml(f'src/runs/{r}/config.yaml', run_name=f'_e126tmp_{r}') for r in ROUTES]
    for c in cfgs: c.out_root = os.path.relpath(a.out, REPO)
    prompters = [make_prompter(c) for c in cfgs]
    urls = a.urls.split(',')
    clients = [[LLMClient(c.model, u, 'x', think=c.think, retries=6, backoff=5) for u in urls] for c in cfgs]
    shared = [True] * 8 if a.share == 'all' else ([i < 4 for i in range(8)] if a.share == 'half' else [False] * 8)
    dev = load_dialogues('sparc', 'dev')
    if a.max_dialogs: dev = dev[:a.max_dialogs]
    outp = os.path.join(a.out, 'dialogs.jsonl')
    done = set()
    if os.path.exists(outp):
        for l in open(outp, encoding='utf-8'):
            if l.strip(): done.add(json.loads(l)['dialog_id'])
    todo = [(i, d) for i, d in enumerate(dev) if str(i) not in done]
    print(f'[e126] carry={a.carry} share={a.share} 待生成 {len(todo)} 段对话', flush=True)
    t_start = time.time(); n_done = [0]

    def run_dialog(item):
        i, dlg = item
        db = dlg['database_id']; vdb = db_path('sparc', db, testsuite=True)
        hist = [[] for _ in ROUTES]          # 每条路线的 interaction 历史:[{'utterance','query'}]
        turns = []
        for j, turn in enumerate(dlg['interaction']):
            q = turn['utterance']
            def gen(r):
                msgs = prompters[r].build(db, hist[r] + [{'utterance': q}])
                cl = clients[r][(i + r) % len(urls)]
                resp = _generate(cl, msgs, cfgs[r].max_tokens)
                raw = snap(structured_postprocess(resp, vdb), db)
                return resp, raw, (rep(raw, db) if raw else '')
            with ThreadPoolExecutor(max_workers=8) as ex:
                outs = list(ex.map(gen, range(8)))
            fixed = [o[2] for o in outs]
            w, info = select(fixed, db)
            commit = fixed[w]
            wsig = (exq(commit, db) or {}).get('sig')
            carried = []
            for r in range(8):
                resp_r = outs[r][0]
                own_sig = (exq(fixed[r], db) or {}).get('sig') if fixed[r] else None
                if not shared[r]:
                    c = resp_r; how = 'own'
                elif a.carry == 'adopt' and own_sig is not None and own_sig == wsig:
                    c = with_sql(resp_r, fixed[r]); how = 'own_agree'
                else:
                    c = with_sql(outs[w][0], commit); how = 'winner'
                hist[r].append({'utterance': q, 'query': c}); carried.append(how)
            turns.append(dict(turn_id=j, question=q, gold=turn['query'], winner=w, commit=commit,
                              n_clusters=info['n_clusters'], win_size=info['size'], carried=carried,
                              raw=[o[1] for o in outs], fixed=fixed, resp=[o[0] for o in outs]))
        with _lock:
            with open(outp, 'a', encoding='utf-8') as f:
                f.write(json.dumps(dict(dialog_id=str(i), db_id=db, turns=turns), ensure_ascii=False) + '\n')
            n_done[0] += 1
            if n_done[0] % 10 == 0:
                el = time.time() - t_start
                print(f'  {n_done[0]}/{len(todo)} 对话  {el/60:.1f} min  ETA {el/n_done[0]*(len(todo)-n_done[0])/60:.0f} min', flush=True)

    def safe(item):
        try: run_dialog(item)
        except Exception as e: print(f'  对话 {item[0]} 失败(可续跑): {type(e).__name__}: {str(e)[:150]}', flush=True)
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        list(ex.map(safe, todo))
    print(f'[e126] 完成,用时 {(time.time()-t_start)/60:.1f} min', flush=True)
    # 每条路线导出 traces.jsonl(pred_sql = 未修复 SQL,与 reserve_pool/chan_eval.py 口径一致)+ 池提交
    D = [json.loads(l) for l in open(outp, encoding='utf-8') if l.strip()]
    D.sort(key=lambda d: int(d['dialog_id']))
    for r, name in enumerate(ROUTES):
        rd = os.path.join(a.out, name.replace('_local', '') + '_ch'); os.makedirs(rd, exist_ok=True)
        with open(os.path.join(rd, 'traces.jsonl'), 'w', encoding='utf-8') as f:
            for d in D:
                for t in d['turns']:
                    f.write(json.dumps(dict(dialog_id=d['dialog_id'], turn_id=t['turn_id'], db_id=d['db_id'],
                                            question=t['question'], gold=t['gold'], pred_sql=t['raw'][r]),
                                       ensure_ascii=False) + '\n')
    rd = os.path.join(a.out, 'pool_commit'); os.makedirs(rd, exist_ok=True)
    with open(os.path.join(rd, 'traces.jsonl'), 'w', encoding='utf-8') as f:
        for d in D:
            for t in d['turns']:
                f.write(json.dumps(dict(dialog_id=d['dialog_id'], turn_id=t['turn_id'], db_id=d['db_id'],
                                        question=t['question'], gold=t['gold'], pred_sql=t['commit']),
                                   ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
