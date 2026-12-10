#!/usr/bin/env python3
"""e197 提示词审计:8 链在同一追问轮(train 第一个 ≥3 轮的段,第 3 轮)实际发出的提示,不调用模型。
输出 prompt_audit/<链>.txt(全文)与摘要:系统提示前 300 字、消息数、示例条数、历史格式、两两系统提示相同率。"""
import difflib, os, sys
sys.path[:0] = [os.getcwd(), 'src', 'src/experiments/e184_sync_gate']
import sync_run as S
from mtsql.state.dialogue import DialogueState


class Stop(Exception): pass


chains, dlgs = S.setup('train')
i = next(x for x, d in enumerate(dlgs) if len(d['interaction']) >= 3); dlg = dlgs[i]
os.makedirs('src/experiments/e197_style_chains/prompt_audit', exist_ok=True)
SYS = {}
for ch in chains:
    st = DialogueState(dialog_id=str(i), db_id=dlg['database_id'])
    for jj in range(2): S.replay(st, ch['orig'][(str(i), jj)], jj)
    got = []; orig = ch['llm'].chat
    def fake(messages, *a, **k): got.append(messages); raise Stop()
    ch['llm'].chat = fake
    try: S.gen_turn(ch, st, i, dlg, 2, False)
    except Stop: pass
    finally: ch['llm'].chat = orig
    m = got[0]
    with open(f'src/experiments/e197_style_chains/prompt_audit/{ch["run"]}.txt', 'w', encoding='utf-8') as f:
        for x in m: f.write(f'=== [{x["role"]}]\n{x["content"]}\n')
    SYS[ch['run']] = m[0]['content'] if m[0]['role'] == 'system' else ''
    print(f'\n#### {ch["run"]}:消息 {len(m)} 条,总字符 {sum(len(x["content"]) for x in m)};think={getattr(ch["cfg"], "think", False)};gen_mode={getattr(ch["cfg"], "gen_mode", "")}')
    print('   系统提示开头:' + SYS[ch['run']][:300].replace('\n', ' | '))
    print('   最后一条用户消息结尾:' + m[-1]['content'][-250:].replace('\n', ' | '))
names = list(SYS)
print('\n## 系统提示两两相同率(difflib ratio)')
for a in names:
    print(f'   {a[:22]:<22} ' + ' '.join(f'{difflib.SequenceMatcher(None, SYS[a], SYS[b]).ratio():.2f}' for b in names))
