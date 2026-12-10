import os, sys
REPO = '/data/fxy/workspace/text2sql-multiturn-GPT'; os.chdir(REPO)
sys.path[:0] = [REPO, 'src', 'src/experiments/e273_select_train', 'src/experiments/e286_em_select', 'src/experiments/e326_cosql_train_mirror']
import sel as S
from repr_gap import CACHES
from ground_rep import mk, contexts, UG
if __name__ == '__main__':
    fn = mk('U')
    for nm in sys.argv[1:]:
        T = CACHES[nm](); C = contexts(T)
        for t, ctx in zip(T, C):
            b = S.select(t, prune=False, use_route=False); v = S.select(t, prune=False, use_route=False, rep_mode=lambda cs, db: fn(cs, db, ctx))
            if b['sql'] == v['sql'] or b['ok'] == v['ok']: continue
            print(f"\n[{nm} {'赢' if v['ok'] else '输'}] {t['db']} d{t['did']} t{t['tid']} Q: {t['q'][:160]}\n  旧 U/G={UG(b['sql'], ctx)}: {b['sql']}\n  新 U/G={UG(v['sql'], ctx)}: {v['sql']}\n  G: {t['gold']}")
