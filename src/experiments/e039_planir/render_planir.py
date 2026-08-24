"""Render a compiled PlanIR dict into the canonical training-target text (the assistant PLAN block
that precedes SQL). Offline (from gold SQL) for training labels; the model learns to emit this from
NL at inference. O.kind kept but de-emphasized; J.tables shown as the minimal relation set."""
import sys, os
sys.path.insert(0, os.path.join(os.getcwd(), 'src/experiments/e039_planir'))
from compile_planir import compile_planir

def render(sql, prev_sql=None):
    p = compile_planir(sql, prev_sql)
    if p is None:
        return None
    okind, ocols, odist = p['O']
    tables, edges = p['J']
    direction, limit = p['K']
    setop, subq = p['X']
    gby, having = p['G']
    scope, inherit = p['D']
    def cs(x): return ', '.join(sorted(x)) if x else '-'
    lines = [
        'PLAN:',
        f'  ENTITY(J.tables): {cs(tables)}',
        f'  OUTPUT(O.cols): {cs(ocols)}{"  [DISTINCT]" if odist else ""}   kind={okind}',
        f'  JOINS(J.edges): {", ".join("=".join(sorted(e)) for e in edges) if edges else "-"}',
        f'  FILTERS(F): {", ".join(f"{c} {o}" for c,o in sorted(p["F"])) if p["F"] else "-"}',
        f'  AGG(A): {cs(p["A"]) if p["A"] else "none"}',
        f'  GROUP(G): {cs(gby) if gby else "-"}{"  HAVING" if having else ""}',
        f'  ORDER(K): {direction or "-"}{"  top-k" if limit else ""}',
        f'  SET/SUBQ(X): {setop}{"  subquery" if subq else ""}',
        f'  DISCOURSE(D): {scope}{"  inherit-constraints" if inherit else ""}',
        f'SQL: {sql}',
    ]
    return '\n'.join(lines)
