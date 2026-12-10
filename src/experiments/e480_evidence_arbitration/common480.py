"""Gold-free routing shared by the archived audit and the causal experiment."""
import re
import sys
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
ROOT = HERE.parents[2]
OLD = EXPS / 'e479_constraint_sharing'
sys.path.insert(0, str(OLD))
from common479 import DATASETS, execute, groups, read, signature, snapshots, write

RECEIVER = 1                            # P2 retains its native planning prompt.
CORE = tuple(k for k in range(7) if k != RECEIVER)
ARMS = ('control', 'current', 'previous')
THINK = re.compile(r'<think>.*?(?:</think>|\Z)', re.S)
OP = re.compile(r'^\s*OPERATION\s*:\s*([A-Z][A-Z_ -]*)', re.I | re.M)


def operations(chains):
    tags = []
    for k in (0, 4):
        found = OP.search(THINK.sub('', chains[k].get('response') or ''))
        tags.append(found.group(1).strip().upper() if found else None)
    return tags


def chains(turn):
    return turn['arms']['independent']['chains']


def sqls(trace):
    return [c['pred_sql'] for c in trace]


def gate(ds, db, raw):
    ranked = groups(ds, db, raw, CORE)
    if (len(ranked) >= 2 and len(ranked[1]) >= 2 and len(ranked[0]) - len(ranked[1]) <= 1
            and all(execute(ds, db, raw[g[0]])[0] == 'ok' for g in ranked[:2])):
        return ranked
    return []


def previous_group(ds, db, raw):
    ranked = groups(ds, db, raw, CORE)
    if ranked and len(ranked[0]) >= 4 and execute(ds, db, raw[ranked[0][0]])[0] == 'ok':
        return ranked[0]
    return []


def old_ids(ds):
    ids = set(read(EXPS/'e476_evolutionary_chains'/'panels.json')[ds]['ids'])
    for ex, folder in [
        ('e477_seven_call_evidence', 'cross_dialogs'),
        ('e478_balanced_evidence', 'dialogs'),
        ('e478_balanced_evidence', 'reference_dialogs'),
        ('e479_constraint_sharing', 'terminal_dialogs'),
        ('e472_private_repaired_history', 'suffixes'),
        ('e471_repaired_consensus', 'slots'),
        ('e471_repaired_consensus', 'semantic_slots'),
    ]:
        ids.update(p.stem.split('-')[1] for p in (EXPS/ex/folder).glob(ds+'-*.json'))
    return ids


def controls_order(ds, did, tid):
    return sha256(f'e480/{ds}/{did}/{tid}'.encode()).digest()[0] % 2
