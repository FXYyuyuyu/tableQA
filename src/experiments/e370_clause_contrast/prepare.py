"""Materialize a fixed, reproducible contrast variant of the bounded trial runner."""
import hashlib,importlib.util,json,pathlib,sys
H=pathlib.Path(__file__).resolve().parent;R=H.parents[2];P=R/'src/experiments/e368_grounded_reflection'
spec=importlib.util.spec_from_file_location('contrast_facts',P/'build_resources.py');F=importlib.util.module_from_spec(spec);spec.loader.exec_module(F)

def sha(value):return hashlib.sha256(value).hexdigest()
def render(case,kind):
    block='\nA different-database training example selected from a reviewed shared-error case. Use its relational structure only; do not copy identifiers or infer that every alternative is wrong.\n'
    value=dict(earlier_questions=case['previous_questions'],question=case['q'],supported_reference_sql=case['gold'])
    if kind!='positive':
        reference=F.facts(case['gold']);proposals=[case['winner']] if kind=='single' else list(dict.fromkeys(case['sqls']))
        deltas=[]
        for sql in proposals:
            facts=F.facts(sql);changes={}
            if 'parse_error' in facts:changes=facts
            else:
                for i,s in enumerate(facts['scopes']):
                    ref=reference.get('scopes',[])[i] if i<len(reference.get('scopes',[])) else {}
                    difference={k:v for k,v in s.items() if k!='scope' and v!=ref.get(k)}
                    if difference:changes[str(i)]=difference
            deltas.append(dict(sql=sql,syntax_differences_from_reference=changes))
        value.update(reference_syntax=reference,untrusted_alternatives=deltas,warning='Syntax differences are not semantic error labels. Some alternatives may be equivalent or already correct.')
    return block+json.dumps(value,ensure_ascii=False)+'\n'

def main():
    cases=list(map(json.loads,(P/'source_vetted/source_cases.jsonl').read_text().splitlines()));support=json.loads((P/'source_vetted/source_support.json').read_text());assert len(cases)==18
    for kind in ['positive','single','pool']:
        rows=[dict(case_id=c['case_id'],db=c['db'],prev_q=c['previous_questions'],q=c['q'],gold=c['gold'],source_dataset=c['dataset'],source_family=c['source_family'],retrieval_sql=c['winner'],rendered_example=render(c,kind),representation='reviewed_sql_clause_contrast') for c in cases]
        (H/f'bank_{kind}.jsonl').write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
    for name in ['base_bank_reviewed.jsonl','demo_drop_union.json','common_resource_quarantine.json']:(H/name).write_bytes((P/name).read_bytes())
    review=dict(approved=True,kind='source_verified_sql_examples_not_generated_causes',reviewer='Codex assistant; not independent human annotation',case_ids=[c['case_id'] for c in cases],families=sorted({c['source_family'] for c in cases}),source_support_file='src/experiments/e368_grounded_reflection/source_vetted/source_support.json',source_support_sha256=sha((P/'source_vetted/source_support.json').read_bytes()),unverified_model_reflections_included=False)
    (H/'resource_review.json').write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n')
    files=['bank_positive.jsonl','bank_single.jsonl','bank_pool.jsonl','base_bank_reviewed.jsonl','demo_drop_union.json'];manifest=dict(approved=True,kind=review['kind'],paired_cases=len(cases),databases=len({c['db'] for c in cases}),families=review['families'],review_sha256=sha((H/'resource_review.json').read_bytes()),files={n:sha((H/n).read_bytes()) for n in files},single_chain_accuracy_gate=False,wait_for=['src/experiments/e368_grounded_reflection/source_vetted/workflow_status.json'])
    assert manifest['paired_cases']>=12 and manifest['databases']>=6 and len(manifest['families'])>=3
    (H/'bank_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    for filename in ['generate.py','evaluate.py','launch_train.py','dev_stack.py']:
        source=(P/filename).read_text().replace('e368','e370').replace('e369_reflection_fullstack','e371_clause_contrast_fullstack').replace('e369','e371').replace('single_reflection','single_contrast').replace('pool_reflection','pool_contrast').replace('e367_pool_contrast','e367_pool_reflection')
        source=source.replace("MODES=['pool_plain','single_contrast','pool_contrast']","MODES=['pool_plain','positive_only','single_contrast','pool_contrast']").replace("ARMS=['pool_plain','single_contrast','pool_contrast']","ARMS=['pool_plain','positive_only','single_contrast','pool_contrast']")
        source=source.replace("for a in ['pool_plain','single_contrast']","for a in ['pool_plain','positive_only','single_contrast']")
        if filename=='generate.py':
            before="for mode,name in [('single_contrast','bank_single.jsonl'),('pool_contrast','bank_pool.jsonl')]:";assert source.count(before)==1;source=source.replace(before,"for mode,name in [('positive_only','bank_positive.jsonl'),('single_contrast','bank_single.jsonl'),('pool_contrast','bank_pool.jsonl')]:")
            source=source.replace('def lesson_block(x):','def lesson_block(x):\n    if x.get(\'rendered_example\'):return x[\'rendered_example\']').replace('completed_chain_turns=3*','completed_chain_turns=len(MODES)*')
            source=source.replace('from collections import Counter','from collections import Counter\nfrom functools import lru_cache\nimport sqlglot\nfrom sqlglot import exp')
            start=source.index('def retrieve(');end=source.index('\ndef lesson_block',start)
            source=source[:start]+'''@lru_cache(maxsize=30000)
def operation_signature(sql):
    try:
        tree=sqlglot.parse_one(sql or '',read='sqlite')
        if tree is None:return None
        scopes=list(tree.find_all(exp.Select))
        return (tree.key,len(scopes),tuple(sorted({type(n).__name__ for n in tree.find_all(exp.AggFunc)})),any(s.args.get('group') for s in scopes),any(s.args.get('order') for s in scopes),any(s.args.get('limit') for s in scopes))
    except Exception:return None

def retrieve(cases,db,questions,current,sqls):
    q=tokens(' '.join(questions[-1:])+' '+current)-{'name','names','id','ids','number','many'}
    signatures={operation_signature(s) for s in sqls};signatures.discard(None);scored=[]
    for x in cases:
        if x['db']==db or bool(x['prev_q'])!=bool(questions):continue
        if operation_signature(x['retrieval_sql']) not in signatures:continue
        v=tokens(' '.join(x['prev_q'][-1:])+' '+x['q'])-{'name','names','id','ids','number','many'}
        if not q&v:continue
        scored.append((len(q&v)/max(1,len(q|v)),x['case_id'],x))
    return max(scored,key=lambda p:(p[0],p[1]))[2] if scored else None
''' + source[end:]
            source=source.replace("retrieve(self.banks[self.mode],target['db'],self.previous,target['q'])","retrieve(self.banks[self.mode],target['db'],self.previous,target['q'],target['sqls'])")
        if filename=='launch_train.py':
            start=source.index('    while True:');end=source.index('    configs={}',start)
            source=source[:start]+'''    for relative in manifest['wait_for']:
        while True:
            p=R/relative
            state=json.loads(p.read_text()).get('state') if p.exists() else None
            if state=='pilot_complete_waiting_review':break
            if state=='pilot_failed':raise RuntimeError('Resource analysis failed; inspect before sharing GPUs')
            time.sleep(15)
'''+source[end:]
            before="    paths=list(H.glob('*.py'))"
            replacement="""    shared=[R/p for p in ['src/experiments/e350_normalized_history/evaluate.py','src/experiments/e350_normalized_history/bounded_match.py','src/experiments/e364_semantic_beam/stream_transport.py','src/experiments/e364_semantic_beam/result_identity.py','src/mtsql/gen/parser.py','src/mtsql/gen/sql_guard.py','src/mtsql/gen/structured.py','src/mtsql/pipeline/runner.py','src/mtsql/planning/transition.py']]
    assert all(p.exists() for p in shared)
    paths=shared+list(H.glob('*.py'))"""
            assert source.count(before)==1;source=source.replace(before,replacement)
        source=source.replace('Three resource arms','Four clause-example arms').replace('完整三臂反思候选','完整四臂SQL对照候选').replace('完整三臂','完整四臂')
        (H/filename).write_text(source)
    paths=list(H.glob('*.py'))+[H/'PREREG.md',H/'bank_manifest.json',H/'resource_review.json']+[H/n for n in files]
    (H/'variant_manifest.json').write_text(json.dumps(dict(files={str(p.relative_to(R)):sha(p.read_bytes()) for p in paths},new_candidate_performance_inspected=False),indent=2)+'\n')
    (H/'README.md').write_text('# e370：共错来源SQL对照候选\n\n四臂：plain/仅正例/单SQL对照/全池SQL对照；使用18个助手已核来源，保留原2611条清洗经验库，机器语法事实而非未经核实的模型原因。两数据集同配置，无单链准确率门，按实际入池验收。资源分析GPU结束后启动完整双train。状态train_workflow_status.json；本页未出现完成指标前不能宣称提升。\n')
    print(json.dumps(dict(resources=manifest['paired_cases'],databases=manifest['databases'],families=manifest['families'],modes=4)))

if __name__=='__main__':main()
