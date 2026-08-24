"""Render a committed turn's SQLState as the compact state block carried as history (e008a/b).

This replaces the full structured response in history: the model sees WHAT was committed
(focus tables / constraints / projection / sql), not HOW the previous turn reasoned — the bet is
that state, not prose, is the right cross-turn contract."""


def render(sql_state: dict, sql: str) -> str:
    st = sql_state or {}
    parts = []
    tabs = st.get('tables') or []
    parts.append(f"focus: {', '.join(tabs) if tabs else '?'}")
    preds = st.get('predicates') or []
    if preds:
        conds = [f"{c} {op} {v}" if v is not None else f"{c} {op}" for (c, op, v) in preds]
        parts.append(f"constraints: {'; '.join(conds)}")
    if st.get('sel_star'):
        proj = 'SELECT *'
    elif st.get('agg'):
        proj = f"{st['agg']}(...)"
    else:
        cols = st.get('sel_cols') or []
        proj = ', '.join(cols) if cols else '?'
    parts.append(f"projection: {proj}")
    if st.get('group_by'):
        parts.append(f"group_by: {', '.join(st['group_by'])}")
    if st.get('order_by'):
        parts.append('order_by: yes')
    if st.get('limit'):
        parts.append('limit: yes')
    parts.append(f"sql: {sql}")
    return '[State]\n' + '\n'.join(parts)
