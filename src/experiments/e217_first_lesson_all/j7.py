#!/usr/bin/env python3
"""e217 J7:各链 首轮 / 追问 在有无首轮经验时的提示差异(不调用模型)。首轮应只多经验段,追问应零差异。"""
import copy, difflib, json, os, sys
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
import sync_run as S
from mtsql.state.dialogue import DialogueState
class Stop(Exception): pass
def cap(ch, st, i, dlg, j):
    got = []; o = ch['llm'].chat
    def f(m, *a, **k): got.append('\n'.join(x['content'] for x in m).splitlines()); raise Stop()
    ch['llm'].chat = f
    try: S.gen_turn(ch, st, i, dlg, j, False)
    except Stop: pass
    finally: ch['llm'].chat = o
    return got[0] if got else []
chains, dlgs = S.setup('train')
i = next(x for x, d in enumerate(dlgs) if len(d['interaction']) >= 2); dlg = dlgs[i]
for ch in chains:
    if ch['run'] not in ('e170_shapefirst_vhfollow', 'e147_plan2', 'e147_chainrw_v2', 'e147_compedit'): continue
    for j in (0, 1):
        st = DialogueState(dialog_id=str(i), db_id=dlg['database_id'])
        for jj in range(j): S.replay(st, ch['orig'][(str(i), jj)], jj)
        a = cap(ch, st, i, dlg, j)
        cfg2 = copy.copy(ch['cfg']); cfg2.lesson_bank = 'src/experiments/e216_first_bank/bank_first.jsonl'; cfg2.lesson_scope = 'first'; cfg2.lesson_k = 3
        from mtsql.gen.prompt import make_prompter
        ch2 = dict(ch, cfg=cfg2, prompter=make_prompter(cfg2))
        st = DialogueState(dialog_id=str(i), db_id=dlg['database_id'])
        for jj in range(j): S.replay(st, ch['orig'][(str(i), jj)], jj)
        b = cap(ch2, st, i, dlg, j)
        d = [l for l in difflib.unified_diff(a, b, lineterm='', n=0) if l.startswith(('+', '-')) and not l.startswith(('+++', '---'))]
        print(f'{ch["run"]:<26} 轮 {j}:差异行 {len(d)}' + (f'(首行:{d[0][:90]})' if d else ''))
