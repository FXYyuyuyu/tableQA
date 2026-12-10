from encode import *
rows=json.loads((H/'aug.json').read_text())
texts=[]
for r in rows:
    outputs=[s.partition('; original ')[2].partition('; reduced ')[0] for _,s in r['texts']]
    if any('; reduced ' not in s for _,s in r['texts']):raise ValueError('missing probe')
    for q,s in r['texts']:
        text=s.partition('; reduced ')[0]+' . result comparison '+('same' if outputs[0]==outputs[1] else 'different')+' . Previous SQL '+s.rpartition(' . Previous SQL ')[2]
        texts.append((q,text))
encode('augnoprobe',texts)
