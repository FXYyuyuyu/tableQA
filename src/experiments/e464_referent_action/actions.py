import re
from sqlglot import errors,exp,parse_one

FORMAT = """Return these three lines:
MODE: DIRECT, ENTITY or DISPLAY
BIND: outer_table_or_alias.column, or NONE
SQL: one SQLite SELECT
Choose DIRECT for a new question, replacement of the previous restriction, or if none of the relations applies. Write the full answer for DIRECT. Choose ENTITY when the current question asks about the entities filtered in the previous turn. Choose DISPLAY when the new answer ranges over entities having a previously displayed attribute value. For ENTITY or DISPLAY write only the outer SQL including all new requirements. BIND names the outer column compared against the chosen relation. The compiler adds the earlier membership condition. Do not output any example or put the prior relation in your SQL."""

def compile_action(response, raw, refs, schema):
    match=re.search(r'(?im)^\s*MODE:\s*(DIRECT|ENTITY|DISPLAY)\b',response)
    if not match:return raw,'unparsed'
    mode=match.group(1)
    if mode=='DIRECT':return raw,'direct'
    key={'ENTITY':'prior_entities','DISPLAY':'prior_display'}[mode]
    if key not in refs:return raw,'missing_relation'
    bind=re.search(r'(?im)^\s*BIND:\s*([a-z_]\w*)\.([a-z_]\w*)\s*$',response)
    if not bind:return raw,'unbound'
    try:t=parse_one(raw,read='sqlite')
    except errors.SqlglotError:return raw,'invalid_sql'
    if not isinstance(t,exp.Select) or not t.args.get('from_'):return raw,'invalid_outer'
    alias,column=bind.groups()
    source,field=refs[key][0].split('.',1)
    tables=[t.args['from_'].this]+[j.this for j in t.args.get('joins',[])]
    found=[x for x in tables if isinstance(x,exp.Table) and x.alias_or_name.lower()==alias.lower()]
    if len(found)!=1 or found[0].name.lower()!=source.lower() or field.lower()!=column.lower():
        return raw,'binding_mismatch'
    if column.lower() not in schema[source.lower()][0]:return raw,'unknown_column'
    predicate=exp.column(column,table=alias,quoted=True).isin(query=refs[key][1].copy())
    return t.where(predicate).sql(dialect='sqlite'),mode.lower()
