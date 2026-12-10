import itertools,json,random,sqlite3
from pathlib import Path
HERE=Path(__file__).resolve().parent
# Domain-specific physical names, descriptions and relation labels.
DOMAINS=[
 ('grants','labs','lab','lab_id','awards','award','points','campus','grant year','grant points'),
 ('maintenance','depots','depot','depot_id','repairs','repair','hours','region','repair year','repair hours'),
 ('libraries','branches','branch','branch_id','loans','loan','days','district','loan year','loan days'),
 ('fieldwork','stations','station','station_id','visits','visit','minutes','zone','visit year','visit minutes'),
 ('health','clinics','clinic','clinic_id','sessions','session','hours','county','session year','session hours')]
def make_world(domain,world):
    name,parent,_,key,child,_,value,region,*_=domain
    ddl=f'CREATE TABLE {parent} ({key} INTEGER PRIMARY KEY, name TEXT, {region} TEXT); CREATE TABLE {child} (record_id INTEGER PRIMARY KEY, {key} INTEGER REFERENCES {parent}({key}), year INTEGER, {value} INTEGER);'
    path=HERE/'worlds'/f'{name}-{world}.sqlite';path.parent.mkdir(exist_ok=True)
    rng=random.Random(51300+world*91+sum(map(ord,name)))
    with sqlite3.connect(path) as db:
        db.executescript(f'DROP TABLE IF EXISTS {child}; DROP TABLE IF EXISTS {parent};'+ddl)
        for i in range(1,33):
            db.execute(f'INSERT INTO {parent} VALUES(?,?,?)',(i,f'{parent[:2].upper()}-{i:02d}',('East','West','North','South')[(i-1)%4]))
            for y in (2021,2022,2023,2024):
                for _ in range(rng.randint(0,5)):
                    db.execute(f'INSERT INTO {child} VALUES(NULL,?,?,?)',(i,y,rng.randint(1,12)))
    return ddl
def item(q,s):return {'q':q,'gold':s}
def build():
    records=[]
    for d in DOMAINS:
        name,p,n,k,c,s,v,region,year_label,value_label=d
        for world in range(4):ddl=make_world(d,world)
        for j,(area,year) in enumerate(zip(['East','West','North','South'],[2021,2022,2023,2021])):
            if j%2==0:
                crit=f'at least two {c} in {year}'
                pred=f'(SELECT COUNT(*) FROM {c} x WHERE x.{k}=p.{k} AND x.year={year}) >= 2'
            else:
                crit=f'no {c} in {year} with more than 8 {v}'
                pred=f'NOT EXISTS (SELECT 1 FROM {c} x WHERE x.{k}=p.{k} AND x.year={year} AND x.{v}>8)'
            stem=f'{p} in the {area} {region} with {crit}'
            namekey=['review list','audit list','planning list','reserve list'][j]
            anchor=item(f'For the {namekey}, give me the IDs of {stem}.',
                        f"SELECT p.{k} FROM {p} p WHERE p.{region}='{area}' AND {pred}")
            distract=[item(f'Across all {p}, how many {c} were there in 2024?',f'SELECT COUNT(*) FROM {c} WHERE year=2024'),
                      item(f'Across the whole database, what is the maximum {v} for a single {s}?',f'SELECT MAX({v}) FROM {c}'),
                      item(f'Which distinct {region} values are in the {p} table?',f'SELECT DISTINCT {region} FROM {p}'),
                      item(f'For the overall report, list the distinct years recorded in {c}.',f'SELECT DISTINCT year FROM {c}')]
            bridge=item(f'As a separate check, how many {p} are in the database altogether?',f'SELECT COUNT(*) FROM {p}')
            op=['give the name of each member and its total '+value_label+' for 2024, including zero totals',
                f'give the names of members that had at least one {s} in 2024',
                f'how many members had no {c} in 2024',
                f'give each member ID and its number of {c} in 2024, including zero counts'][j]
            where=f'p.{k} IN ({anchor["gold"]})'
            final=[
                f'SELECT p.name,COALESCE(SUM(x.{v}),0) FROM {p} p LEFT JOIN {c} x ON x.{k}=p.{k} AND x.year=2024 WHERE {where} GROUP BY p.{k},p.name',
                f'SELECT p.name FROM {p} p WHERE {where} AND EXISTS (SELECT 1 FROM {c} x WHERE x.{k}=p.{k} AND x.year=2024)',
                f'SELECT COUNT(*) FROM {p} p WHERE {where} AND NOT EXISTS (SELECT 1 FROM {c} x WHERE x.{k}=p.{k} AND x.year=2024)',
                f'SELECT p.{k},COUNT(x.record_id) FROM {p} p LEFT JOIN {c} x ON x.{k}=p.{k} AND x.year=2024 WHERE {where} GROUP BY p.{k}'][j]
            ref=item(f'Back to the {namekey}: {op}.',final)
            explicit=item(f'For {stem}, {op}.',final)
            for condition,ts in [('short',[anchor,bridge,ref]),('near',distract+[anchor,bridge,ref]),('far',[anchor]+distract+[bridge,ref]),('explicit',[anchor]+distract+[bridge,explicit])]:
                records.append(dict(family=f'{name}-{j}',db=name,ddl=ddl,condition=condition,turns=ts,anchor=ts.index(anchor)))
    (HERE/'dialogues.json').write_text(json.dumps(records,indent=1))
if __name__=='__main__':build()
