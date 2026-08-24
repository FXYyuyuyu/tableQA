"""Multiple candidate GENERATORS = diverse INPUT constructions. Each strategy is used in the FORM
that maximizes its own accuracy (measured on the pool): forcing a uniform structured CoT on every
strategy HURT scratch (-10pp) while it HELPED rewrite (+5pp) -- the reasoning scaffold interacts with
the strategy. And cot-derived evidence does not discriminate anyway, so there is no reason to trade
generation quality for it. So: scratch/edit stay PLAIN, rewrite/cot REASON. Four generators keep the
oracle diversity high (dropping one cost ~9pp oracle).

  edit    : PLAIN edit of the previous SQL for the current question (concise; may propagate errors)
  rewrite : decontextualize the current question into a standalone one, reason, then SQL
  scratch : PLAIN, full history NL + schema, solve from zero (no error inheritance)
  cot     : structured INTENT->LINKING->PROJECTION->SQL (forces deliberation; adds a distinct branch)

Unified interface: build_messages(source, ctx) -> chat messages ; parse(source, response) -> SQL.
"""
import re
from t2sql.genutil import postprocess

GENERATORS = ('edit', 'rewrite', 'scratch', 'cot')

_STEPS = (
    "Reason in these steps, then give the SQL:\n"
    "1. INTENT: what exactly is the CURRENT question asking for? Name the answer's entity and "
    "attribute(s); if it wants to IDENTIFY entities (not one attribute), say so.\n"
    "2. LINKING: which table(s)/column(s) hold that answer? For each, state WHY (cite the column name "
    "or example values matching the question words).\n"
    "3. PROJECTION: exactly which columns go in SELECT (whole row, or specific)? Justify.\n"
    "4. SQL: the final SQLite query on ONE line, prefixed 'SQL:'.")

_END = "\nGive ONLY the final SQLite query on one line, prefixed 'SQL:'."


def _schema_text(sch, block):
    lines = [f'  {t}({", ".join(sorted(c))})' for t, c in sch['by_tab'].items()]
    return 'Database schema:\n' + '\n'.join(lines) + (('\n\n' + block) if block else '')


def build_messages(source, ctx):
    """ctx = {sch, block, interaction, db}. interaction[-1] = current turn (no 'query'); prior turns
    carry their selected 'query'."""
    inter = ctx['interaction']
    cur = inter[-1]['utterance']
    sch_txt = _schema_text(ctx['sch'], ctx['block'])
    qa = []                                                  # prior (question -> selected SQL)
    for t in inter[:-1]:
        qa.append(f"Question: {t['utterance']}")
        if t.get('query'):
            qa.append(f"SQL: {t['query']}")
    hist_block = '\n'.join(qa) or '  (none)'

    if source == 'edit':                                     # PLAIN edit-from-previous-SQL
        prev_sql = next((inter[k].get('query') for k in range(len(inter) - 2, -1, -1)
                         if inter[k].get('query')), None)
        content = (f"{sch_txt}\n\nConversation so far:\n{hist_block}\n\n"
                   f"Previous SQL:\n{prev_sql or '(none — first turn)'}\n\n"
                   f"CURRENT question: {cur}\n\n"
                   "Edit the previous SQL minimally to answer the current question." + _END)
    elif source == 'scratch':                                # PLAIN from-scratch: questions ONLY, no
        hq = '\n'.join(f'  turn{k+1}: {t["utterance"]}' for k, t in enumerate(inter[:-1]))  # prior SQL
        content = (f"{sch_txt}\n\nConversation so far (questions):\n{hq or '  (none)'}\n"
                   f"  current: {cur}\n\n"
                   "Considering the FULL history, answer the CURRENT question from scratch (you are NOT "
                   "given and must NOT reuse any previous SQL)." + _END)
    elif source == 'rewrite':                                # decontextualize + reason
        hq = '\n'.join('  - ' + t['utterance'] for t in inter[:-1]) or '  (none)'
        content = (f"{sch_txt}\n\nConversation history (questions only):\n{hq}\n\n"
                   f"CURRENT question: {cur}\n\n"
                   "First REWRITE the current question into a single self-contained question that "
                   "inlines all needed context (state it after 'REWRITTEN:'). Then " + _STEPS)
    elif source == 'cot':                                    # structured schema-linking CoT
        content = (f"{sch_txt}\n\nConversation so far:\n{hist_block}\n\n"
                   f"CURRENT question: {cur}\n\n" + _STEPS)
    else:
        raise ValueError(source)
    return [{'role': 'user', 'content': content}]


def parse(source, response):
    """Uniform extraction: the query after 'SQL:' (else the last SELECT statement)."""
    m = re.search(r'SQL:\s*(.+)', response or '', re.S)
    raw = m.group(1).strip() if m else (response or '')
    sels = re.findall(r'(?is)\bselect\b.+?(?:;|`|$)', raw)
    return postprocess((sels[-1] if sels else raw).strip().strip('`').rstrip(';').strip())
