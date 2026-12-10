#!/usr/bin/env python3
"""e195:e170 池 8 链,所有追问轮"独立模式"(不给此前各轮答案,只给问句历史与检索示例)单遍生成。
独立模式下本轮输出只依赖问句历史(检索也只用问句,见 PREREG),不依赖本链此前输出 ⇒ 每轮在"重放原运行此前各轮"的状态上生成即可,无级联。
首轮直接复用原运行。输出标准运行目录 src/runs/{e195|e195d}_ind_<链>/(traces.jsonl,可直接 chan_eval)。
用法:python indep_run.py train|dev [--workers 8]"""
import argparse, json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
import sync_run as S
from mtsql.state.dialogue import DialogueState
from mtsql.pipeline.trace import TraceWriter


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('split'); ap.add_argument('--workers', type=int, default=8)
    A = ap.parse_args()
    chains, dlgs = S.setup(A.split)
    tag = 'e195d' if A.split == 'dev' else 'e195'
    writers = []
    for ch in chains:
        rd = f'src/runs/{tag}_ind_{ch["run"]}'
        os.makedirs(rd, exist_ok=True); ch['cfg'].run_name = os.path.basename(rd)
        writers.append(TraceWriter(rd))
    todo = [i for i in range(len(dlgs)) if not all(w.is_done(str(i)) for w in writers)]
    print(f'{A.split}:待跑 {len(todo)} / {len(dlgs)} 段', flush=True)
    inner = ThreadPoolExecutor(max_workers=8 * A.workers); lk = threading.Lock(); cnt = [0, 0]

    def chain_dialog(c, i):
        ch = chains[c]; dlg = dlgs[i]; did = str(i)
        out = []
        for j in range(len(dlg['interaction'])):
            o = ch['orig'][(did, j)]
            if j == 0:
                out.append(dict(o, replayed=True, independent=False)); continue
            st = DialogueState(dialog_id=did, db_id=dlg['database_id'])
            for jj in range(j): S.replay(st, ch['orig'][(did, jj)], jj)
            t = S.gen_turn(ch, st, i, dlg, j, True)
            t['replayed'] = False; t['independent'] = True
            out.append(t)
        return out

    def one(i):
        res = list(inner.map(lambda c: chain_dialog(c, i), range(len(chains))))
        for c, w in enumerate(writers):
            if w.is_done(str(i)): continue
            for t in res[c]: w.write_turn(t)
            w.finish_dialog(str(i), res[c])
        with lk:
            cnt[0] += 1
            if cnt[0] % 20 == 0: print(f'  {cnt[0]}/{len(todo)} 段', flush=True)
        return i

    with ThreadPoolExecutor(max_workers=A.workers) as ex:
        list(ex.map(one, todo))
    print('全部完成', flush=True)


if __name__ == '__main__':
    main()
