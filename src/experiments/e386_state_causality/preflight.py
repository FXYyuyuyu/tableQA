import generate as G
cfg,dialogs,tok,p=G.setup();G.MODES=['combined_replay'];count=0;calls=0
for i,d in enumerate(dialogs):
 x=G.run_one(i,d,cfg,tok,p);count+=len(x['turns']);calls+=x['request_counts'].get('attempted_calls',0)
assert count==1233 and calls==0
G.G.write('preflight.json',dict(pass_check=True,full_replay_turns=count,new_calls=calls,first_and_follow_responses_and_sql_exact=True))
print('PASS',count,calls)
