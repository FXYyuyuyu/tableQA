from pathlib import Path
h=Path(__file__).resolve().parent;p=h.parent/'e386_state_causality'
s=(p/'generate.py').read_text()
s=s.replace('from variants import render_variant',"sys.path.insert(0,str(H.parent/'e386_state_causality'))\nfrom variants import render_variant\nfrom decision import PROMPT,catalog,parse,compile_note,observation")
s=s.replace("MODES=['combined_replay','no_hash','wrapper','role_links']","MODES=['role_replay','role_only','role_contract']")
s=s.replace("H.parent/'e385_grounded_state/dialogs_sparc.jsonl'","H.parent/'e386_state_causality/dialogs_sparc.jsonl'")
s=s.replace("t['arms']['combined']","t['arms']['role_links']").replace("'e385_combined'","'e386_role_links'")
s=s.replace('render_variant(self.previous_state,self.mode,',"render_variant(self.previous_state,'role_links',")
s=s.replace("  n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs.get('think',True)));budget=min(max_tokens,16384-n-128)",'''  if self.tid>0 and self.mode!='role_replay':
   choices=catalog(self.previous_state,R/f'data/sparc/database/{OLD[self.did]["db"]}/{OLD[self.did]["db"]}.sqlite')
   if choices['roles']:
    payload=dict(schema=self.schema,user_questions=[dict(turn=i,text=q) for i,q in enumerate(self.questions)],current_turn=self.tid,previous_submitted_sql=self.previous_sql,choices=choices)
    pm=[dict(role='system',content=PROMPT),dict(role='user',content=json.dumps(payload,ensure_ascii=False,sort_keys=True))]
    nplan=len(self.tokenizer.apply_chat_template(pm,tokenize=True,add_generation_prompt=True,enable_thinking=False));bp=min(1600,16384-nplan-128)
    pk=G.request_key(pm,bp,{'think':False})
    if pk in self.cache:
     raw,origin=self.cache[pk];self.counts['shared_calls']+=1;self.last.append(dict(stage='plan',prompt_sha256=pk,prompt_tokens=nplan,max_tokens=bp,shared_from=origin))
    else:
     raw=self.call(pm,1600,{'think':False},'plan');self.cache[pk]=(raw,self.mode)
    plan,errors=parse(raw,choices,self.questions)
    self.plan_record=dict(triggered=True,raw=raw,accepted=bool(plan['roles']) and not errors,errors=errors,plan=plan,choices=choices)
    self.counts['role_plans']+=1;self.counts['role_plan_accepted' if self.plan_record['accepted'] else 'role_plan_abstained']+=1
    if self.plan_record['accepted']:messages[-1]['content']+=compile_note(plan,choices,self.mode=='role_contract')
  n=len(self.tokenizer.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,enable_thinking=kwargs.get('think',True)));budget=min(max_tokens,16384-n-128)''')
s=s.replace("self.mode=='combined_replay'","self.mode=='role_replay'")
s=s.replace("paired.case=BANK[case_id];assert", "paired.case=BANK[case_id];paired.schema=p._pm.get_db_prompt(p._args,db);assert")
s=s.replace("paired.tid=j;arms={}","paired.tid=j;paired.questions=[q['utterance'] for q in d['interaction'][:j+1]];arms={}")
s=s.replace("paired.mode=mode;paired.last=[];paired.previous_state=", "paired.mode=mode;paired.last=[];paired.plan_record=dict(triggered=False);paired.previous_sql=states[mode].commits[-1].pred_sql if j else None;paired.previous_state=")
s=s.replace("trace.update(requests=", "trace.update(role_decision=copy.deepcopy(paired.plan_record),role_observation=observation(paired.plan_record['plan'],paired.plan_record['choices'],facts) if paired.plan_record.get('accepted') else [],requests=")
s=s.replace("('combined_replay',m)","('role_replay',m)").replace("['arms']['combined']","['arms']['role_links']").replace("arms['combined_replay']","arms['role_replay']")
s=s.replace('completed_chain_turns=4*','completed_chain_turns=len(MODES)*')
(h/'generate.py').write_text(s)
s=(p/'evaluate.py').read_text().replace("MODES=['combined_replay','no_hash','wrapper','role_links']","MODES=['role_replay','role_only','role_contract']")
s=s.replace("arm='role_links'","arm='role_contract'").replace("d['pools']['combined_replay_add8']","d['pools']['role_replay_add8']")
s=s.replace("[('no_hash','combined_replay'),('wrapper','combined_replay'),('role_links','combined_replay'),('role_links','no_hash')]","[('role_only','role_replay'),('role_contract','role_replay'),('role_contract','role_only')]")
s=s.replace("e385_grounded_state/candidate_cache.pkl","e386_state_causality/candidate_cache.pkl").replace("e385_grounded_state/em_cache.pkl","e386_state_causality/em_cache.pkl")
s=s.replace("    save(f'report_{STAGE}.json',out);return out",'''    counts={mode:dict(triggered=0,accepted=0,abstained=0,invalid=0,observed_equalities=0,chosen_roles=0) for mode in MODES}
    for dialog in read('sparc'):
        for turn in dialog['turns']:
            for mode,a in turn['arms'].items():
                dec=a.get('role_decision',{});v=counts[mode]
                if dec.get('triggered'):
                    v['triggered']+=1;v['accepted']+=bool(dec.get('accepted'));v['abstained']+=not bool(dec.get('accepted'));v['invalid']+=bool(dec.get('errors'))
                for ob in a.get('role_observation',[]):v['chosen_roles']+=1;v['observed_equalities']+=ob['column_equalities_observed_in_one_scope']
    out['role_decision_diagnostics']=counts
    save(f'report_{STAGE}.json',out);return out''')
(h/'evaluate.py').write_text(s)
