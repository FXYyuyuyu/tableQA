#!/usr/bin/env python3
"""Dump the EXACT prompt that was sent to the LLM for a given dev turn (dialog i, turn j),
reproducing main.py:decode()'s setup (same seed -> same static shots). Shows system + few-shot +
schema + prior turns + the current open question -- i.e. everything the model saw when it chose
its (possibly wrong) columns.

Usage: python scripts/dump_prompt.py --i 1 --j 0
"""
import argparse, os, random, sys, types
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from util.prompt import PromptMaker
from util.example import Example


def make_args():
    # mirror the baseline log dir: deepseek-v4-pro seed42 eot_pf content3 db4 shot_per_db4 coe
    a = types.SimpleNamespace(
        dataset='sparc', gpt='deepseek-v4-pro', seed=42, api_doc=False, pf='eot',
        content=3, db=4, shot_per_db=4, coe=True, dca=False, api_key=None, base_url=None)
    a.static = a.db * a.shot_per_db
    a.log_path = os.path.join('log', 'sparc',
        'deepseek-v4-pro__seed_42__eot_pf__content_3__db_4__shot_per_db_4__coe')  # reuse cached shot.bin
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--i', type=int, default=1)
    ap.add_argument('--j', type=int, default=0)
    a = ap.parse_args()
    args = make_args()
    random.seed(args.seed)
    Example.configuration(args.dataset)
    train = Example.load_dataset(args.dataset, 'train')
    dev = Example.load_dataset(args.dataset, 'dev')
    Example.use_database_testsuite()

    pm = PromptMaker(args=args)
    shots = pm.get_static_shots(train, args)

    ex = dev[a.i]
    db_id = ex['database_id']
    # build interaction up to and including turn j (current turn's query left open)
    interaction = []
    for k in range(a.j + 1):
        interaction.append({'utterance': ex['interaction'][k]['utterance']})
        if k < a.j:                                   # prior turns carry their GOLD query (teacher context)
            interaction[-1]['query'] = ex['interaction'][k].get('query', '')
    prompt = pm.get_prompt(args, db_id, interaction, shots)

    print(f"### dialog {a.i}, turn {a.j}   db={db_id}")
    print(f"### current question: {ex['interaction'][a.j]['utterance']}")
    print(f"### gold: {ex['interaction'][a.j].get('query','')}")
    print(f"### messages: {len(prompt)}  (system + {len(prompt)-1} turns)\n")
    # print the full message list; truncate the middle few-shot block for readability
    for idx, m in enumerate(prompt):
        role = m['role'].upper()
        content = m['content']
        # keep system + the LAST 6 messages (current db schema + dialog) in full; summarize shots
        if idx == 0 or idx >= len(prompt) - 8:
            print(f"\n----- [{idx}] {role} -----\n{content}")
        elif idx == 1:
            print(f"\n----- [1..{len(prompt)-9}] FEW-SHOT block ({args.static} shots, {len(prompt)-9} msgs) -- collapsed -----")
            # show just the first shot's schema so you can see the format
            print(content[:1200] + ('...' if len(content) > 1200 else ''))
    print("\n\n### NOTE: to see the schema the model had for THIS db, look at the last USER msg with 'Database schema:'")


if __name__ == '__main__':
    main()
