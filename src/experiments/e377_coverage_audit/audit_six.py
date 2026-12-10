import json,pickle,sys,signal,sqlite3,hashlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
H=Path(__file__).resolve().parent;R=H.parents[2]
sys.path[:0]=[str(R),str(R/'src'),str(R/'src/experiments/e350_normalized_history')]
from bounded_match import compare_pair
from eval.exec_eval import postprocess,remove_distinct
def norm(s):return remove_distinct(postprocess(s))
def worker(x):
 def alarm(*_):raise TimeoutError('six-case audit 180s deadline')
 signal.signal(signal.SIGALRM,alarm);signal.alarm(180)
 try:
  paths=[R/f'data/sparc/database/{x["db"]}/{x["db"]}.sqlite']+sorted((R/'src/experiments/e278_train_testsuite/suite_train'/x['db']).glob('*.sqlite'))
  assert len(paths)>1,'No suite: cannot call original EX test-suite correctness'
  results=[]
  for p in paths:
   results.append(dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),raw=compare_pair(p,x['raw'],x['gold'],'order by' in x['gold'].lower()),normalized=compare_pair(p,norm(x['raw']),norm(x['gold']),'order by' in norm(x['gold']).lower())))
  return dict(x,executions=results,unknown=None)
 except Exception as e:return dict(x,unknown=repr(e))
 finally:signal.alarm(0)
def main():
 P=R/'src/experiments/e376_chainrw_retrieval';cache=pickle.loads((P/'candidate_cache.pkl').read_bytes());meta={(x['did'],x['tid']):x for x in map(json.loads,(R/'src/experiments/e367_pool_reflection/census.jsonl').read_text().splitlines()) if x['dataset']=='sparc'};cases=[]
 for d in map(json.loads,(P/'dialogs_sparc.jsonl').read_text().splitlines()):
  for t in d['turns']:
   x=meta[d['did'],t['tid']];tr=t['arms']['semantic_rw'];v=cache['sparc',tr['committed_sql'],x['gold'],d['db']]['value']
   if x['all_wrong'] and v['labels'][v['sql']]['normal']['ts']:
    cases.append(dict(did=d['did'],tid=t['tid'],db=d['db'],q=x['q'],previous=x['previous_questions'],gold=x['gold'],raw=tr['committed_sql'],prepared=v['sql'],normalized=norm(v['sql']),response=tr['response']))
 assert len(cases)==6
 with ProcessPoolExecutor(6) as pool:results=list(pool.map(worker,cases))
 assert all(x['unknown'] is None for x in results),results
 (H/'six_reexecution.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
 summary=[]
 for x in results:
  summary.append(dict(did=x['did'],tid=x['tid'],db=x['db'],original={k:x['executions'][0][k] for k in ['raw','normalized']},suite={k:dict(passed=sum(e[k] is True for e in x['executions'][1:]),failed=sum(e[k] is False for e in x['executions'][1:]),skipped_invalid_gold=sum(e[k] is None for e in x['executions'][1:])) for k in ['raw','normalized']}))
 # A concrete multiplicity witness: duplicate credit scores must contribute per customer.
 con=sqlite3.connect(':memory:');con.executescript('CREATE TABLE customer(cust_ID INT PRIMARY KEY,state TEXT,credit_score INT); CREATE TABLE loan(cust_ID INT); INSERT INTO customer VALUES(1,"A",600),(2,"A",600),(3,"B",900);INSERT INTO loan VALUES(1),(2),(3);')
 witnesses=[]
 for x in cases:
  if x['db']=='loan_1':witnesses.append(dict(did=x['did'],tid=x['tid'],raw=con.execute(x['raw']).fetchall(),gold=con.execute(x['gold']).fetchall(),normalized=con.execute(norm(x['raw'])).fetchall()))
 con.close();out=dict(dataset='sparc',split='train',suite_kind='e278 frozen synthetic train suite, not official dev suite',cases=summary,distinct_dialogues=len({x['did'] for x in cases}),multiplicity_counterexamples=witnesses,unknowns=0)
 (H/'six_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n');print(json.dumps(out,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
