"""Unified training-unit serializer (user 2026-07-23): every training unit — DPO history/chosen/
rejected, clean replay, recovery — is rendered in the ONE canonical format B0 produces at inference.
Diversity from the 5 branches is preserved ONLY in the SQL CONTENT (different wrong SQL, different
polluted histories), never in the serialization template. This eliminates the train/inference
format mismatch and prevents DPO from learning 'plan-format vs raw-format' instead of
'correct-SQL vs wrong-SQL'.

The canonical format == export_sft.py's gold_plan (INTENT/OPERATION/LINK/PROJECTION/SQL), which is
exactly what B0 was trained to emit and what it carries as history at inference.
"""
from mtsql.state import sql_state as S


def render_plan(sql, is_refine):
    """Canonical B0 assistant unit for ANY sql. is_refine sets OPERATION (multi-turn signal)."""
    st = S.extract(sql)
    tabs = ', '.join(st.tables) if st.tables else '-'
    if st.agg == 'count':
        need = 'quantity (count)'
    elif st.sel_star:
        need = 'whole-entity'
    else:
        need = f"attrs ({', '.join(st.sel_cols) if st.sel_cols else '-'})"
    op = 'REFINE' if is_refine else 'SCRATCH'
    proj = '* (whole entity)' if st.sel_star else (', '.join(st.sel_cols) or 'COUNT')
    return f'INTENT: {need}\nOPERATION: {op}\nLINK: tables=[{tabs}]\nPROJECTION: {proj}\nSQL: {sql}'


def canonical_history(branch_data, dialog_id, turn_id):
    """History for a polluted state = the branch's OWN committed pred SQL for turns 0..turn_id-1,
    each re-serialized into the canonical plan (so it looks exactly like B0's own carried history).
    Returns list[{'utterance','query'}] or None if a prior turn is missing."""
    h = []
    for j in range(turn_id):
        pt = branch_data.get((dialog_id, j))
        if pt is None:
            return None
        sql = pt.get('pred_sql', '') or 'SELECT *'
        h.append({'utterance': pt['question'], 'query': render_plan(sql, is_refine=(j > 0))})
    return h
