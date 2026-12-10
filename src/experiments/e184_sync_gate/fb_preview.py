#!/usr/bin/env python3
"""e188 J7:每类链找第一个反馈开火的追问轮,截获发给模型的提示,与无反馈时逐字比较,只打印差异。"""
import difflib, os, sys
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
import sync_run as S
from mtsql.state.dialogue import DialogueState


class Stop(Exception): pass


def capture(ch, st, i, dlg, j, fb):
    got = []
    orig = ch['llm'].chat
    def fake(messages, *a, **k): got.append(messages); raise Stop()
    ch['llm'].chat = fake
    try: S.gen_turn(ch, st, i, dlg, j, False, fb)
    except Stop: pass
    finally: ch['llm'].chat = orig
    return got[0] if got else None


def flat(m): return '\n'.join(f'[{x["role"]}] {x["content"]}' for x in m).splitlines()


chains, dlgs = S.setup('train')
for ch in chains[:3] + chains[6:]:          # structured(e055)/ plan2 / edit / chainrw / compedit
    for i, dlg in enumerate(dlgs):
        st = DialogueState(dialog_id=str(i), db_id=dlg['database_id']); hit = False
        for j in range(len(dlg['interaction'])):
            if j > 0:
                fb = S.fb_note(st.commits[-1].pred_sql, dlg['database_id'], 'sparc')
                if fb:
                    a = capture(ch, st, i, dlg, j, ''); b = capture(ch, st, i, dlg, j, fb)
                    print(f'\n######## {ch["run"]} 段 {i} 轮 {j}:差异行')
                    for l in difflib.unified_diff(flat(a), flat(b), lineterm='', n=1): print('   ' + l[:300])
                    hit = True; break
            S.replay(st, ch['orig'][(str(i), j)], j)
        if hit: break
