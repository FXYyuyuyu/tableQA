"""Require order-invariant 8B agreement on a template-translated contrast."""
import json
import os
from concurrent.futures import ThreadPoolExecutor
import requests
from evidence import context, explicit_request, prompt
from score518 import H, load, summary, replay

URL = os.environ.get('SELECTOR_URL','http://127.0.0.1:8017/v1/chat/completions')


def judge(text):
    body = dict(model='Qwen3-8B',messages=[dict(role='user',content=text)],temperature=0,
                max_tokens=3,chat_template_kwargs=dict(enable_thinking=False))
    with requests.Session() as session:
        session.trust_env = False
        response = session.post(URL,json=body,timeout=180)
        response.raise_for_status()
    return response.json()['choices'][0]['message']['content'].strip()


def main():
    rows = load()
    jobs = []
    for i,r in enumerate(rows):
        if r['split']!='dev' or not r.get('nl') or not r['execution_available']:
            continue
        prev = rows[i-1]
        for changed in range(1+bool(prev.get('nl'))):
            for order in (False,True):
                prior = prev['alt_sql' if changed else 'sql']
                jobs.append(((i,bool(changed),order,'nl'),prompt(r,prior,order,True)))
                candidates = [s+'\n'+card.split('\n',1)[1] for s,card in zip((r['sql'],r['alt_sql']),r['sides'])]
                raw = (context(r,prior,True)+'\nA: '+candidates[int(order)]+'\nB: '+candidates[1-int(order)]
                       +'\nWhich answers the last question in context? Reply A or B.')
                jobs.append(((i,bool(changed),order,'sql'),raw))
    with ThreadPoolExecutor(max_workers=4) as pool:
        answers = dict(zip((key for key,_ in jobs),pool.map(judge,(text for _,text in jobs))))
    report = {}
    for mode in ('nl','sql'):
        scores = {(i,c):int(a=='B' and answers[i,c,True,mode]=='A') for (i,c,o,m),a in answers.items()
                  if not o and m==mode}
        broad = summary(rows,scores,0)
        scores = {k:v for k,v in scores.items() if explicit_request(rows[k[0]])}
        picks = replay(rows,scores,0)
        narrow = {k:v for k,v in scores.items() if rows[k[0]]['margin']<=1}
        report[mode] = dict(metrics=summary(rows,scores,0),before_entity_screen=broad,margin_one=summary(rows,narrow,0),
                            flips=[i for i,v in enumerate(picks) if v])
    report['answers'] = [[list(k),v] for k,v in answers.items()]
    (H/'natural_results.json').write_text(json.dumps(report,indent=1))
    print(report['nl'],report['sql'])


if __name__=='__main__':
    main()
