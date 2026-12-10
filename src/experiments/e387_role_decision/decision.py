"""Closed choices with verbatim user citations; never a semantic truth certificate."""
import json,re,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'e386_state_causality'))
from variants import options,render_variant
PROMPT='''Select the relationship role needed by the CURRENT question from the supplied schema options. Earlier SQL is fallible. Use only original user wording as semantic evidence. Do not invent literals, conditions, identifiers, or SQL. Different FK columns between the same tables can mean different roles; a composite FK is one relationship.
First decide whether the CURRENT question actually requires any of the listed relationships. The options are NOT mandatory. A table being mentioned does not establish that a relationship is needed; a question about its attributes or aggregate can need none. Use relation_use="not_needed" for that case, "uncertain" when unresolved, and "choose" only when a listed relationship is required by the wording or an explicitly established reference.
Return one JSON object with exactly these fields:
{"relation_use":"not_needed","roles":[],"grain":null,"constraints":[]}
When relation_use is choose, roles must be nonempty entries {"id":"r0","turn":0,"quote":"exact user words"}. When relation_use is not_needed or uncertain, roles must be empty.
Select zero or more listed role IDs; an empty roles list means abstain if the question does not resolve the role. For grain, use null if uncertain; otherwise {"kind":"entity_rows" or "relationship_rows","entity":"t0","turn":0,"quote":"exact user words"}. Choose the table whose entities/records are requested or measured; do not assume joined rows equal distinct entities. For constraints use zero or more {"id":"c0","action":"keep" or "drop" or "reconsider","turn":0,"quote":"exact user words"}. These actions concern only supplied previous SQL clauses. Current conditions are still derived by the SQL writer from the current question. A changed requested output need not change the qualifying population; explicit scope changes can remove prior restrictions. Use reconsider or omit when retention is uncertain. Cite real words, never SQL or an earlier generated rewrite. Do not add any fields or free-form explanation.'''

def catalog(state,db_path):
 edges=options(state,db_path)
 roles={f'r{i}':r for i,r in enumerate(edges)}
 tabs=sorted({x[k] for x in edges for k in ['source_table','target_table']}|{v.lower() for s in state.get('scopes',[]) for v in s.get('tables',{}).values() if v!='derived/unresolved'})
 constraints={}
 for s in state.get('scopes',[]):
  for k,v in s.get('clauses',{}).items():
   if k in ['where','having']:constraints[f'c{len(constraints)}']=dict(scope=s['scope'],clause=k,sql=v)
 return dict(roles=roles,entities={f't{i}':t for i,t in enumerate(tabs)},constraints=constraints)
def parse(raw,choices,questions):
 try:
  text=raw.split('</think>')[-1].strip()
  if text.startswith('```') and text.endswith('```'):text=re.sub(r'^```(?:json)?\s*','',text)[:-3].strip()
  x=json.loads(text)
  if not isinstance(x,dict) or set(x)-{'relation_use','roles','grain','constraints'}:raise ValueError('Unexpected fields')
  def evidence(v):
   i=v.get('turn');q=v.get('quote')
   if type(i) is not int or not 0<=i<len(questions) or not isinstance(q,str) or not q.strip() or q not in questions[i]:raise ValueError('Citation not an exact user span')
  use=x.get('relation_use')
  if use not in ['not_needed','uncertain','choose']:raise ValueError('Missing or invalid relation-use decision')
  roles=x.get('roles',[])
  if not isinstance(roles,list):raise ValueError('roles must be a list')
  if (use=='choose')!=bool(roles):raise ValueError('Relation-use decision conflicts with selection')
  for v in roles:
   if not isinstance(v,dict) or set(v)!={'id','turn','quote'} or v['id'] not in choices['roles']:raise ValueError('Unknown role or fields')
   evidence(v)
  if len({r['id'] for r in roles})!=len(roles):raise ValueError('Duplicate role')
  grain=x.get('grain')
  if grain is not None:
   if not isinstance(grain,dict) or set(grain)!={'kind','entity','turn','quote'} or grain['kind'] not in ['entity_rows','relationship_rows'] or grain['entity'] not in choices['entities']:raise ValueError('Unknown grain/entity or fields')
   evidence(grain)
  constraints=x.get('constraints',[])
  if not isinstance(constraints,list):raise ValueError('constraints must be a list')
  for v in constraints:
   if not isinstance(v,dict) or set(v)!={'id','action','turn','quote'} or v['id'] not in choices['constraints'] or v['action'] not in ['keep','drop','reconsider']:raise ValueError('Unknown constraint/action or fields')
   evidence(v)
  if len({v['id'] for v in constraints})!=len(constraints):raise ValueError('Duplicate constraint')
  return dict(relation_use=use,roles=roles,grain=grain,constraints=constraints),[]
 except (ValueError,TypeError,KeyError) as exc:return dict(relation_use='uncertain',roles=[],grain=None,constraints=[]),[str(exc)]
def compile_note(plan,choices,full):
 if not plan['roles']:return ''
 out=dict(selected_roles=[dict(v,relation=choices['roles'][v['id']]) for v in plan['roles']])
 if full:
  g=plan['grain'];out['target_grain']=dict(g,table=choices['entities'][g['entity']]) if g else None
  out['previous_clause_decisions']=[dict(v,previous=choices['constraints'][v['id']]) for v in plan['constraints']]
 return '\nClosed-choice interpretation proposal with mechanically checked identifiers and verbatim user citations (citations do not prove semantic correctness). Verify the role against the CURRENT question; a prior clause may be wrong. Respect the requested entity/record grain rather than accidentally counting duplicate qualifying relationship rows. Re-derive new conditions from the current question; no new condition is authorized by this proposal.\n'+json.dumps(out,ensure_ascii=False,sort_keys=True)+'\nKeep the original response format.\n'
def observation(plan,choices,state):
 # Necessary syntactic evidence only; alternative encodings can be correct.
 import sqlglot
 seen=[]
 for scope in state.get('scopes',[]):
  binding={b['expression']:b['bound'] for b in scope.get('bindings',[]) if b['bound']};pairs=set()
  for edge in scope.get('join_equalities',[]):
   try:
    e=sqlglot.parse_one(edge['expression'],read='sqlite');a=binding.get(e.this.sql());b=binding.get(e.expression.sql())
    if a and b:pairs.add((tuple(x.lower() for x in a),tuple(x.lower() for x in b)))
   except Exception:continue
  seen.append(pairs)
 out=[]
 for v in plan.get('roles',[]):
  role=choices['roles'][v['id']];expected=[((role['source_table'],a),(role['target_table'],b)) for a,b in role['column_pairs']]
  hit=any(all(pair in scope or pair[::-1] in scope for pair in expected) for scope in seen)
  out.append(dict(role=v['id'],column_equalities_observed_in_one_scope=hit,interpretation='necessary observation only; false may be IN/EXISTS/other encoding, true is not semantic proof'))
 return out
