import copy,re
from dataclasses import replace
from mtsql.state.sql_state import extract
MODES=['independent','shared_all','block_prev','sql_prev','gated_sql_prev']
def replace_sql(text,sql,old_sql=None):
 matches=list(re.finditer(r'(?im)^\s*SQL\s*:\s*.*$',text or ''))
 if not matches:
  if (text or '').strip()==(old_sql or '').strip():return sql
  raise ValueError('No unambiguous terminal SQL field; refuse history rewrite')
 m=matches[-1];return text[:m.start()]+'SQL: '+sql
def intervene(state,mode,winners,winner_slot,slot,votes,same_signature):
 original=copy.deepcopy(state.commits)
 if not original or winner_slot is None or mode=='independent':return original,False
 winner=winners[-1]
 if mode=='shared_all':state.commits=copy.deepcopy(winners);return original,True
 if mode=='block_prev':state.commits[-1]=copy.deepcopy(winner);return original,True
 if mode=='gated_sql_prev' and votes<4:return original,False
 if same_signature:return original,False
 c=state.commits[-1];state.commits[-1]=replace(c,pred_sql=winner.pred_sql,carried_text=replace_sql(c.carried_text,winner.pred_sql,c.pred_sql),sql_state=extract(winner.pred_sql).to_dict())
 return original,True
