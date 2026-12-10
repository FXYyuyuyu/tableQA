"""Compile a small, schema-bound entity/activity query plan."""
FIELDS=('id','name','event_count','measure_sum','entity_count')
GRAMMAR={
    'scope':['list','all'], 'grain':['per_entity','global'],
    'event_filter':['any','has','missing'], 'year':'integer for related events or null for all years',
    'outputs':list(FIELDS),
}
INSTRUCTIONS=(
    'Choose RAW if the request needs an operation outside this grammar, including ranking, a minimum '
    'activity threshold other than presence, comparisons of values, or a different projection. '
    'Otherwise choose PLAN and fill all fields. Outputs is an ordered array. any retains entities '
    'including those with zero matching events; has and missing filter by existence. '
    'Year qualifies events, not entities. Global entity_count counts qualifying entity IDs. '
    'Per-entity produces one record per entity, even when two names coincide. '
    'Return one JSON object with keys mode (PLAN or RAW), plan, and sql (a standalone fallback SQLite query).'
)

def compile_plan(plan, table, parent, key, child, value):
    if not isinstance(plan,dict) or set(plan)!=set(GRAMMAR):
        return None
    scope,grain,qual,year,outputs=(plan[k] for k in GRAMMAR)
    if not all(x in choices for x,choices in [(scope,GRAMMAR['scope']),(grain,GRAMMAR['grain']),(qual,GRAMMAR['event_filter'])]):
        return None
    if year is not None and (type(year)!=int or not 1<=year<=9999):
        return None
    if not isinstance(outputs,list) or not outputs or any(x not in FIELDS for x in outputs):
        return None
    if grain=='global' and any(x in ('id','name') for x in outputs):
        return None
    join=f'x.{key}=p.{key}'+(f' AND x.year={year}' if year is not None else '')
    events=f'FROM {child} x WHERE {join}'
    measures={'id':f'p.{key}','name':'p.name','event_count':f'(SELECT COUNT(*) {events})',
              'measure_sum':f'(SELECT COALESCE(SUM(x.{value}),0) {events})','entity_count':'1'}
    if grain=='global':
        measures['entity_count']='COUNT(*)'
        for k in ('event_count','measure_sum'):
            measures[k]=f'COALESCE(SUM({measures[k]}),0)'
    filters=[]
    if scope=='list':
        filters.append(f'p.{key} IN (SELECT {key} FROM {table})')
    if qual!='any':
        filters.append(('NOT ' if qual=='missing' else '')+f'EXISTS (SELECT 1 {events})')
    return 'SELECT '+', '.join(measures[k] for k in outputs)+f' FROM {parent} p'+(' WHERE '+' AND '.join(filters) if filters else '')
