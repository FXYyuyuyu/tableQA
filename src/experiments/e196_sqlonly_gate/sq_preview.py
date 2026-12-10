#!/usr/bin/env python3
"""e196 J7:每类链(structured / plan2 / chainrw / compedit)第 1 段第 2 轮,截获 锚定 vs 只撤上一轮 SQL 的提示,逐字比较。"""
import difflib, os, sys
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
import sync_run as S
from mtsql.state.dialogue import DialogueState


class Stop(Exception): pass


def capture(ch, st, i, dlg, j, ind):
    got = []; orig = ch['llm'].chat
    def fake(messages, *a, **k): got.append(messages); raise Stop()
    ch['llm'].chat = fake
    try: S.gen_turn(ch, st, i, dlg, j, ind)
    except Stop: pass
    finally: ch['llm'].chat = orig
    return got[0] if got else None


flat = lambda m: '\n'.join(f'[{x["role"]}] {x["content"]}' for x in m).splitlines()
chains, dlgs = S.setup('train')
for ch in [chains[0], chains[1], chains[6], chains[7]]:
    i = next(x for x, d in enumerate(dlgs) if len(d['interaction']) >= 3); dlg = dlgs[i]; st = DialogueState(dialog_id=str(i), db_id=dlg['database_id'])
    for jj in range(2): S.replay(st, ch['orig'][(str(i), jj)], jj)
    a = capture(ch, st, i, dlg, 2, False); b = capture(ch, st, i, dlg, 2, 'sql')
    print(f'\n######## {ch["run"]}')
    for l in difflib.unified_diff(flat(a), flat(b), lineterm='', n=0): print('   ' + l[:220])
