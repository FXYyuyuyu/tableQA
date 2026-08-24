#!/usr/bin/env python3
"""[NEW, zero-API] Test whether a NON-PARAMETRIC lexical column-name matcher recovers the gold
column on the SQL-schema-error turns, where the LLM (both SQL-gen and independent linking) failed.

Hypothesis from the [1-0] prompt dump: gold column is often the one whose NAME lexically matches the
question word ("abbreviations" -> airlines.Abbreviation), which the model's parametric intuition
overrode (it picked airports.AirportCode). A lexical/retrieval matcher should recover these.

Two metrics (parallel to test_indep_linking.py):
  * pairwise discrimination: of turns with a distinct gold-col and pred-wrong-col, how often does
    lexical(gold) > lexical(pred_wrong)?  (this is what makes it usable as evidence)
  * top-k recovery: does the lexical top-k include the gold col pred missed, and exclude pred's wrong col?

Usage: python scripts/test_lexical_linking.py
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from t2sql import schema as schema_mod, dbcontent
from scripts.test_indep_linking import schema_error_turns


def stem(w):
    for suf in ('ies', 'es', 's', 'ing', 'ed'):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[:-len(suf)] + ('y' if suf == 'ies' else '')
    return w


def toks(s):
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', s)                     # split camelCase
    return set(stem(w) for w in re.findall(r'[a-z]+', s.lower()) if len(w) > 2)


def qtokens(q, hist):
    text = ' '.join(hist) + ' ' + q
    return set(stem(w) for w in re.findall(r'[a-z]+', text.lower()) if len(w) > 2)


def col_score(col, qtok, values=None):
    """Lexical link strength of a column NAME to the question. Optionally +value overlap."""
    ct = toks(col)
    if not ct:
        return 0.0
    overlap = len(ct & qtok)
    exact = 2.0 if ct and ct.issubset(qtok) else 0.0              # whole col name words all in question
    v = 0.0
    if values:                                                    # question mentions an actual DB value of this col
        vt = set()
        for val in values:
            vt |= toks(str(val))
        v = 0.5 if (vt & qtok) else 0.0
    return exact + overlap + v


def main():
    SCH = schema_mod.load()
    turns = schema_error_turns()
    print(f'schema-linking error turns: {len(turns)}\n')

    pair_n = pair_gold_wins = 0
    rec1 = rec3 = repeat3 = 0
    n_toprec = 0
    for t in turns:
        sch = SCH[t['db_id']]
        qtok = qtokens(t['q'], t['hist'])
        vidx = dbcontent.value_index(t['db_id'], sch)
        # score every column in the db
        scores = {}
        for tab, cols in sch['by_tab'].items():
            for c in cols:
                scores[c.lower()] = max(scores.get(c.lower(), 0.0),
                                        col_score(c, qtok, vidx.get((tab, c))))
        ranked = sorted(scores, key=lambda c: -scores[c])
        top3 = set(ranked[:3]); top1 = ranked[0] if ranked else None

        gc, pc = t['gc'], t['pc']
        miss = gc - pc                    # gold cols pred missed (the ones to recover)
        wrong = pc - gc                   # pred's wrong cols
        # pairwise discrimination: distinct gold col vs pred wrong col
        gcol = next((c for c in miss if c in scores), None)
        wcol = next((c for c in wrong if c in scores), None)
        if gcol and wcol:
            pair_n += 1
            if scores[gcol] > scores[wcol]:
                pair_gold_wins += 1
        # top-k recovery
        if miss:
            n_toprec += 1
            if top1 in miss: rec1 += 1
            if miss & top3: rec3 += 1
            if wrong & top3: repeat3 += 1

    print("=== NON-PARAMETRIC lexical column-name matcher ===")
    if pair_n:
        print(f"  pairwise: lexical(gold) > lexical(pred_wrong): {pair_gold_wins}/{pair_n} "
              f"({100*pair_gold_wins/pair_n:.0f}%)   [>50% = usable evidence]")
    if n_toprec:
        print(f"  top-1 hits gold col pred missed : {rec1}/{n_toprec} ({100*rec1/n_toprec:.0f}%)")
        print(f"  top-3 hits gold col pred missed : {rec3}/{n_toprec} ({100*rec3/n_toprec:.0f}%)")
        print(f"  top-3 STILL includes pred wrong : {repeat3}/{n_toprec} ({100*repeat3/n_toprec:.0f}%)")
    print("\ncompare to LLM independent-linking: recover 5-8%, repeat 35-45%")


if __name__ == '__main__':
    main()
