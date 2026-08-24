"""e042 layer-B schema pruning: pick the tables to KEEP for a turn (multi-turn aware).

  oracle_keep(gold_sql)      : tables the gold SQL uses (perfect-recall CEILING; needs gold, not deployable)
  heuristic_keep(inter, sch) : deployable — tables whose name/columns token-overlap ANY dialogue
                               question, UNION prior-turn tables (multi-turn inheritance). Keeps >=1.
"""
import re
import sqlglot
from sqlglot import exp

_STOP = {'the', 'of', 'and', 'for', 'are', 'all', 'what', 'which', 'how', 'many', 'list', 'show',
         'find', 'give', 'me', 'their', 'that', 'with', 'from', 'name', 'names', 'is', 'in', 'to',
         'these', 'those', 'them', 'there', 'each', 'by', 'do', 'does', 'has', 'have', 'a', 'an'}


def _toks(s):
    return {w for w in re.findall(r'[a-z][a-z0-9]+', (s or '').lower()) if w not in _STOP and len(w) > 2}


def _tables_of(sql):
    try:
        ast = sqlglot.parse_one((sql or '').replace('"', "'"), read='sqlite')
        return {t.name.lower() for t in ast.find_all(exp.Table) if t.name}
    except Exception:
        return set()


def oracle_keep(gold_sql):
    return _tables_of(gold_sql) or None


_PRUNE_SYS = ('You are a schema linker for multi-turn SQL. Given a database schema and a conversation, '
              'output ONLY the tables needed to answer the LAST question (resolving pronouns via the '
              'earlier turns). Favor RECALL: include a table if it might be needed. '
              'Answer as a comma-separated list of exact table names, nothing else.')


def llm_keep(llm, db_id, tab_cols, interaction, prev_sqls, fk, cache):
    """LLM forward pruning (RSL-SQL style) + recall safety net (prior-turn tables + FK neighbors).
    One no-think LLM call per distinct (db, question-sequence); cached. Returns table set to keep."""
    key = (db_id, tuple(t.get('utterance', '') for t in interaction))
    if key in cache:
        llm_tabs = cache[key]
    else:
        schema = '\n'.join(f'{t}({", ".join(sorted(c))})' for t, c in tab_cols.items())
        qs = '\n'.join(f'{i + 1}. {t["utterance"]}' for i, t in enumerate(interaction))
        try:
            resp = llm.chat([{'role': 'system', 'content': _PRUNE_SYS},
                             {'role': 'user', 'content': f'Schema:\n{schema}\n\nConversation:\n{qs}\n\nTables:'}],
                            max_tokens=64, think=False)
        except Exception:
            resp = ''
        rl = resp.lower()
        llm_tabs = {t for t in tab_cols if t in rl}
        cache[key] = llm_tabs
    keep = set(llm_tabs)
    for ps in (prev_sqls or []):                       # recall net 1: inherited tables (cheap, +1.4 recall)
        keep |= _tables_of(ps)
    if fk:                                             # recall net 2 (opt-in): FK neighbors — +2.6 recall
        keep |= {b for a, b in fk if a in keep}         # but +25pp kept%, so OFF by default (pass fk=None)
    return keep or None


def heuristic_keep(interaction, tab_cols, prev_sqls=None, min_keep=1):
    """interaction: [{'utterance',...}]; tab_cols: {table: set(cols)} for this db; prev_sqls: prior
    turns' pred SQL (inherited tables). Returns lowercased table set to keep."""
    q_toks = set()
    for turn in interaction:
        q_toks |= _toks(turn.get('utterance', ''))
    keep = set()
    scored = []
    for tab, cols in tab_cols.items():
        name_toks = _toks(tab) | {tab.lower()}
        col_toks = set()
        for c in cols:
            col_toks |= _toks(c)
        ov = len(q_toks & (name_toks | col_toks))
        if ov > 0:
            keep.add(tab)
        scored.append((ov, tab))
    # multi-turn inheritance: always keep tables used in prior committed SQL
    for ps in (prev_sqls or []):
        keep |= _tables_of(ps)
    if len(keep) < min_keep:                       # never prune to empty: keep top-scored
        for ov, tab in sorted(scored, reverse=True)[:max(min_keep, 2)]:
            keep.add(tab)
    return keep or None
