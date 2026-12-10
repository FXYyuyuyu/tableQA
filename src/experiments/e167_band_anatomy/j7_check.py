"""J7:paradigms 路线的提示词差异核验——打桩 _chat 记录真实送出的消息,对比 answer_shape 开/关。"""
import sys, types; sys.path[:0] = ['src', '.']
from mtsql.common import bootstrap_paths; bootstrap_paths()
from mtsql.config import RunConfig
from mtsql.gen.prompt import make_prompter
import mtsql.gen.paradigms as P
REC = []
P._chat = lambda llm, msgs, mt, think=False: (REC.append(msgs), 'INTENT: x\nSQL: SELECT 1')[1]
C = types.SimpleNamespace
for m in ('plan2', 'edit', 'chainrw'):
    out = {}
    for flag in (False, True):
        cfg = RunConfig.from_yaml(f'src/experiments/e167_band_anatomy/e167_shape_{m}.yaml', run_name='_j7')
        cfg.answer_shape = flag
        pp = make_prompter(cfg)
        res = []
        for commits in ([], [C(utterance='Show all singers.', carried_text='SELF-CONTAINED: Show all singers.\nSQL: SELECT * FROM singer', pred_sql='SELECT * FROM singer')]):
            REC.clear(); P.MODES[m](cfg, None, pp, C(commits=commits, interaction=lambda **k: []), 'concert_singer', 'How many are from France?', None)
            res.append([list(x) for x in REC])
        out[flag] = res
    for i, name in enumerate(('首轮', '追问')):
        a, b = out[False][i], out[True][i]
        nd = [(ci, mi) for ci in range(len(a)) for mi in range(len(a[ci])) if a[ci][mi] != b[ci][mi]]
        print(f'{m} {name}:调用 {len(a)} 次,不同的消息 {[(ci, a[ci][mi]["role"]) for ci, mi in nd]};'
              f'增加字符 {sum(len(b[ci][mi]["content"]) - len(a[ci][mi]["content"]) for ci, mi in nd)}')
