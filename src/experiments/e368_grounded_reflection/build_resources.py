"""New resource-analysis mechanism: explicit AST facts plus deliberate reasoning."""
import importlib.util,json,os,sys
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
os.environ['E364_TRANSPORT_LOG']=str(H)
spec=importlib.util.spec_from_file_location('reflection_builder',R/'src/experiments/e367_pool_reflection/build_resources.py');B=importlib.util.module_from_spec(spec);spec.loader.exec_module(B)
os.environ['E364_TRANSPORT_LOG']=str(H)
# The imported builder's default log directory must not mix two pilot versions.
B.StreamingClient.chat.__globals__['H']=H
import sqlglot
from sqlglot import exp


def facts(sql):
    try:
        tree=sqlglot.parse_one(sql,read='sqlite');scopes=[]
        for i,s in enumerate(tree.find_all(exp.Select)):
            scopes.append(dict(scope=i,select=[x.sql(dialect='sqlite') for x in s.expressions],distinct=bool(s.args.get('distinct')),from_=s.args.get('from_').sql(dialect='sqlite') if s.args.get('from_') else None,joins=[j.sql(dialect='sqlite') for j in s.args.get('joins') or []],**{k:s.args[k].sql(dialect='sqlite') if s.args.get(k) else None for k in ['where','group','having','order','limit']}))
        return dict(root=type(tree).__name__,scopes=scopes)
    except Exception as exc:return dict(parse_error=str(exc),sql=sql)


original=B.prompts
def prompts(case,stage):
    messages,mapping=original(case,stage)
    if stage=='blind':statements=mapping
    elif stage=='single':statements=dict(P=case['winner'],REFERENCE=case['gold'])
    else:statements=dict(**{f'P{i}':s for i,s in enumerate(case['sqls'])},REFERENCE=case['gold'])
    data={i:facts(sql) for i,sql in statements.items()}
    messages[-1]['content']+='\n\nMachine-extracted SQL syntax facts (not a correctness judgment):\n'+json.dumps(data,ensure_ascii=False)+'\n\nCURRENT target utterance, not an earlier target:\n'+case['q']
    return messages,mapping

B.H=H;B.THINK=True;B.OUTPUT_TOKENS=4500;B.prompts=prompts
B.BLIND+=''' The target is the CURRENT utterance, interpreted with prior questions only where they supply an antecedent or still-active constraint. A composite utterance may contain a question, clarification, and revised request; resolve that discourse rather than independently answering its earlier parts. SQL syntax facts are authoritative about what clauses exist: do not invent missing/extra DISTINCT, grouping, joins, or limits. A potential data value not existing is not itself a language ambiguity. SQLite identifier casing is not a semantic error. Check joint answer scope, not one phrase. Include target_question (verbatim current utterance) in JSON. If an issue is merely output convention, say so.'''
B.REFLECT+=''' First privately compare the machine-extracted clause facts and the actual utterance. The CURRENT target may inherit or revise previous constraints; justify either choice from discourse. Do not treat an earlier question as the current target. Quoted evidence must come from the utterances, not the reference. A JOIN with correct DISTINCT may be equivalent to IN; do not claim error just because syntax differs. Identifier casing is not an SQLite error. A sorted full list does not select maximal entities. Describe the reference's actual clauses accurately. If you criticize the reference in reference_support, status cannot be SUPPORTED_ERROR. Include target_question (verbatim current utterance), affected_candidates (IDs), and factual_delta (actual clause differences). Do not create a lesson from annotation-only preferences or speculative requirements.'''

if __name__=='__main__':B.main()
