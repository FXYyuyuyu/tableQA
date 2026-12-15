"""Native three-slot rollouts from identical, already generated donor trajectories."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic

HERE = Path(__file__).resolve().parent
EXPS = HERE.parent
sys.path.insert(0, str(EXPS / 'e543_native_evidence'))
from run543 import read,write,data_without_labels,G,configure,native,setup_slots,OpenAI,as_hint
from empty482 import commit
from evidence543 import render_card,control_card
from semantics import prepare_turn,retained

ARMS = ('native','text','fact','protected_text','protected_fact','guard_only',
        'p7','p1','concat','aligned','public')
DUAL = ARMS[6:]
COMMON = ('Solve the latest request using your normal complete SQL workflow. '
          'Treat any supplied observation as a hypothesis. '
          'Apply it only within its stated relation or operation. '
          'Use your own dialogue history to validate still-applicable requirements. '
          'When the user retracts, replaces or changes the topic, drop the affected requirement. '
          'Keep your usual answer format.')
GUARD = ('Use your own history to identify the parts that should stay and the exact parts '
         'the latest user overturns. Carry the relevant constraints forward. Keep your normal format.')


def archive(ds, ids):
    path = EXPS / 'e392_history_factorial' / f'dialogs_{ds}.jsonl'
    out = {}
    with path.open() as source:
        for line in source:
            record = json.loads(line)
            did = record['did']
            if did in ids:
                out[did] = [t['arms']['independent']['chains'] for t in record['turns']]
    if set(out) != set(ids):
        raise RuntimeError('Missing native archive trajectories')
    return out


def freeze(ds):
    data = data_without_labels(ds)
    legacy = read(EXPS/'e543_native_evidence'/f'plan_{ds}.json')
    used = {data[d][0][0] for d in legacy['ids']}
    rank = lambda d: hashlib.sha256(f'544/scoped/v1/{ds}/{d}'.encode()).digest()
    order = sorted(legacy['reserve'], key=lambda d:(data[d][0][0] in used, rank(d)))
    native_archive = archive(ds, order)
    plans = {}
    for did in order:
        db = data[did][0][0]
        qs = [q for _,q in data[did]]
        specs = []
        donors = [[dict(sql=turn[k]['pred_sql'],response=turn[k]['response']) for k in (0,6)]
                  for turn in native_archive[did]]
        for tid, current in enumerate(donors):
            spec = prepare_turn(ds,db,qs,tid,current,donors[tid-1] if tid else ())
            specs.append(spec)
        plans[did] = dict(db=db,specs=specs)
    confirmed = order[:32]
    targeted = [d for d in order[32:] if any(s and s['p7_intent'] for s in plans[d]['specs'])][:12]
    for panel, ids in (('natural',confirmed),('targeted',targeted)):
        output={d:plans[d] for d in ids}
        write(HERE/f'plan_{panel}_{ds}.json',output)
        print(ds,panel,len(ids),sum(len(r['specs']) for r in output.values()),
              sum(spec is not None for r in output.values() for spec in r['specs']),
              sum(bool(spec and spec['p7_intent']) for r in output.values() for spec in r['specs']),flush=True)


def hint(ds,db,arm,spec,own):
    if arm=='native' or spec is None or arm in DUAL and not spec['p7_intent']:
        return '', {}
    item = spec['evidence']
    local = retained(ds,db,own,spec)
    if arm=='guard_only':
        return GUARD, {}
    if arm=='text':
        return as_hint(control_card(ds,db,item,[])), {}
    if arm=='fact':
        return as_hint(render_card(item)), {}
    packet = dict(quoted_words=spec['quote'], cue=spec['cue'], change=spec['operation'],
                  area=spec['location'])
    if local:
        packet['private_requirements_to_check'] = local
    if arm in ('protected_text','public'):
        packet['observation'] = control_card(ds,db,item,[])
        if arm=='public':
            packet['independent_part'] = dict(quoted_words=spec['quote'],
                explicit_prior_words=spec['p7_intent']['previous_quote'])
    if arm=='protected_fact':
        packet['observation'] = render_card(item)
    if arm in ('p1','concat','aligned'):
        packet['database_evidence'] = render_card(spec['p1_binding'])
    if arm in ('p7','concat','aligned'):
        packet['interpretation'] = {k:v for k,v in spec['p7_intent'].items()
                                    if k in ('quote','target','interpretation','previous_quote') and v}
    if arm=='aligned':
        packet['semantic_link'] = ('The binding can realize this interpretation only for the same '
                                   'object and role named in quoted_words. Apply that specific '
                                   'change without using the binding to redefine unrelated requirements.')
    return COMMON+'\n'+json.dumps(packet,ensure_ascii=False), local


class Runner:
    def __init__(self,ds):
        self.ds=ds
        native.HERE=HERE
        (HERE/'requests'/ds).mkdir(parents=True,exist_ok=True)
        self.tok, self.cfg, self.prompts = setup_slots(ds,(5,))
        self.models=[OpenAI(base_url=f'http://127.0.0.1:{p}/v1',api_key='EMPTY',
                            timeout=360,max_retries=1) for p in (8017,8018)]

    def close(self):
        for model in self.models:
            model.close()

    def generate(self,did,db,qs,tid,state,message):
        configure(self.cfg[5],db)
        model = self.models[(int(did)+5)%2]
        client = native.SingleCall(model,self.tok,self.cfg[5],message,self.ds)
        conv=dict(database_id=db,interaction=[dict(utterance=q,query='') for q in qs])
        then=monotonic()
        G._run_turn(self.cfg[5],client,self.prompts[5],state,int(did),conv,tid)
        seconds=monotonic()-then
        request=read(HERE/'requests'/self.ds/f'{client.key}.json')
        return dict(sql=state.commits[-1].pred_sql or '', request=client.key,
                    usage=request['usage'],wall_seconds=seconds,commit=asdict(state.commits[-1]))


def run(ds, suite='natural'):
    specs = read(HERE/f'plan_{suite}_{ds}.json')
    original=archive(ds,specs)
    data=data_without_labels(ds)
    out=HERE/'rollouts'/suite/ds
    out.mkdir(parents=True,exist_ok=True)
    runner=Runner(ds)
    def roll(did,arm):
        destination=out/f'{did}-{arm}.json'
        if destination.exists():
            return
        selected=specs[did]
        questions=[q for _,q in data[did]]
        prev=[commit(turn[5]) for turn in original[did]]
        sync = next((i for i,spec in enumerate(selected['specs']) if spec and
                    (spec['p7_intent'] or arm not in DUAL)),len(questions))
        # Include the arm's exact native prefix, with no hypothesis from the
        # future. Once intervened, roll that arm forward with its own commits.
        state=G.DialogueState(dialog_id=did,db_id=selected['db'],commits=list(prev[:sync]))
        turns=[]
        for tid,q in enumerate(questions):
            if tid<sync:
                turns.append(dict(sql=prev[tid].pred_sql or '',request=None,sent=False,
                                  usage={},wall_seconds=0,commit=asdict(prev[tid]),retain={}))
                continue
            spec=selected['specs'][tid]
            own=state.commits[-1].pred_sql if state.commits else ''
            message,fences=hint(ds,selected['db'],arm,spec,own)
            row=runner.generate(did,selected['db'],questions,tid,state,message)
            turns.append(dict(row,sent=bool(message),retain=fences))
        write(destination,turns)
        return did,arm
    try:
        with ThreadPoolExecutor(int(os.getenv('WORKERS','38'))) as pool:
            work=[pool.submit(roll,did,arm) for did in specs for arm in ARMS]
            for i,future in enumerate(as_completed(work),1):
                future.result()
                if i%25==0 or i==len(work):
                    print(ds,i,len(work),flush=True)
    finally:
        runner.close()


if __name__=='__main__':
    command,ds=sys.argv[1:3]
    {'freeze':freeze,'run':run}[command](ds,*sys.argv[3:])
