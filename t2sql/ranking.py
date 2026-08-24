"""Learning-to-Rank evaluation of the energy potentials over a REAL K-candidate set per question.

The decoder's job is within-question ranking: given K candidates for one turn, push the EX-correct
ones to the top. So we evaluate group ranking metrics (Top-1 / MRR / Recall@k / NDCG), compare:
  - generation-order baseline (what greedy/first-sample gives)
  - unary energy ranking (φ_valid + φ_ground)
  - trajectory ranking (unary + pairwise φ_trans via Viterbi)  -- vs per-turn unary
  - ORACLE ceiling (a correct candidate exists in the K at all)
"""
import math
from t2sql import executor, state as state_mod, evidence, transition


# ----------------------------------------------------------------- per-candidate energy + state
def annotate(cand, w):
    """cand: {'sql','correct','db_id','utterance'}. Fill _unary energy and _state (cached)."""
    ex = executor.run(cand['sql'], cand['db_id'])
    st = state_mod.extract(cand['sql'], ex)
    cand['_state'] = st
    cand['_unary'] = (w.get('valid', 1.0) * evidence.phi_valid(ex)
                      + w.get('ground', 1.0) * evidence.phi_ground(cand['utterance'], ex))
    return cand


# ----------------------------------------------------------------- ranking metrics (on bool list)
def top1(rel):       return 1.0 if rel and rel[0] else 0.0
def hit_at_k(rel, k): return 1.0 if any(rel[:k]) else 0.0
def mrr(rel):
    for i, x in enumerate(rel):
        if x: return 1.0 / (i + 1)
    return 0.0
def recall_at_k(rel, k):
    tot = sum(rel)
    return (sum(rel[:k]) / tot) if tot else float('nan')
def ndcg_at_k(rel, k):
    dcg = sum(1.0 / math.log2(i + 2) for i, x in enumerate(rel[:k]) if x)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, sum(rel))))
    return (dcg / ideal) if ideal else float('nan')
def oracle(rel):     return 1.0 if any(rel) else 0.0


def rank_by(cands, key):
    """Return relevance(bool) list ordered by `key` ascending (lower energy first), stable."""
    order = sorted(range(len(cands)), key=lambda i: (key(cands[i]), i))
    return [bool(cands[i]['correct']) for i in order]


def denotation_key(ex):
    """Column-permutation-invariant denotation key (matches EX semantics better than raw rows).
    Returns None only for EXECUTION ERRORS (always wrong). Empty results DO cluster -- a query can
    legitimately return 0 rows, so empties must be allowed to win their cluster."""
    if ex.status != 'ok':
        return None
    order = sorted(range(len(ex.columns)), key=lambda i: ex.columns[i].lower())
    return frozenset(tuple(r[i] for i in order) for r in ex.rows)        # empty -> frozenset()


def self_consistency_energy(cands):
    """Execution self-consistency (MBR-Exec): energy = -(size of the candidate's denotation
    cluster), robust to column order. Errors/empties dispreferred (energy +1)."""
    from collections import Counter
    keys = [denotation_key(executor.run(c['sql'], c['db_id'])) for c in cands]
    cnt = Counter(k for k in keys if k is not None)
    return {id(c): (1.0 if keys[i] is None else -cnt[keys[i]]) for i, c in enumerate(cands)}


def cross_model_energy(cands):
    """Reward denotations produced INDEPENDENTLY by multiple distinct source models:
    energy = -(# distinct base models in this denotation cluster). Stronger than single-model SC."""
    from collections import defaultdict
    keys = [denotation_key(executor.run(c['sql'], c['db_id'])) for c in cands]
    srcs = defaultdict(set)
    for i, c in enumerate(cands):
        if keys[i] is not None:
            srcs[keys[i]].add(str(c.get('source', '?')).split('+')[0])   # strip '+snap'
    return {id(c): (1.0 if keys[i] is None else -len(srcs[keys[i]])) for i, c in enumerate(cands)}


# ----------------------------------------------------------------- trajectory Viterbi (unary+pairwise)
def viterbi(turns, w):
    """turns: list of {'cands':[annotated cand], 'move':str}. Returns chosen index per turn
    minimizing Σ unary + Σ w_trans·φ_trans. Global min-energy path = backward revision."""
    wt = w.get('trans', 1.0)
    T = len(turns)
    INF = float('inf')
    dp = [[INF] * len(turns[t]['cands']) for t in range(T)]
    bp = [[-1] * len(turns[t]['cands']) for t in range(T)]
    for j, c in enumerate(turns[0]['cands']):
        dp[0][j] = c['_unary']
    for t in range(1, T):
        move = turns[t]['move']
        for j, c in enumerate(turns[t]['cands']):
            best, arg = INF, -1
            for i, p in enumerate(turns[t - 1]['cands']):
                pt = evidence.phi_trans(move, p['_state'], c['_state'], c['sql'])
                e = dp[t - 1][i] + wt * pt
                if e < best:
                    best, arg = e, i
            dp[t][j] = best + c['_unary']
            bp[t][j] = arg
    # backtrack from best final
    last = min(range(len(turns[-1]['cands'])), key=lambda j: dp[-1][j])
    path = [0] * T
    path[-1] = last
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t][path[t]]
    return path


def viterbi_base(turns, w, base_key='_unary'):
    """Like viterbi() but the per-candidate unary energy is read from `base_key` (e.g. the strong
    cross-model+SC ranker), so pairwise φ_trans is tested as an INCREMENT over the best unary."""
    wt = w.get('trans', 1.0)
    T = len(turns)
    INF = float('inf')
    dp = [[INF] * len(turns[t]['cands']) for t in range(T)]
    bp = [[-1] * len(turns[t]['cands']) for t in range(T)]
    for j, c in enumerate(turns[0]['cands']):
        dp[0][j] = c[base_key]
    for t in range(1, T):
        move = turns[t]['move']
        for j, c in enumerate(turns[t]['cands']):
            best, arg = INF, -1
            for i, p in enumerate(turns[t - 1]['cands']):
                pt = evidence.phi_trans(move, p['_state'], c['_state'], c['sql'])
                e = dp[t - 1][i] + wt * pt
                if e < best:
                    best, arg = e, i
            dp[t][j] = best + c[base_key]
            bp[t][j] = arg
    last = min(range(len(turns[-1]['cands'])), key=lambda j: dp[-1][j])
    path = [0] * T
    path[-1] = last
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t][path[t]]
    return path
