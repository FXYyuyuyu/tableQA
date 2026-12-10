from probe import *
if __name__=='__main__':
    ds=sys.argv[1];write(H/f'dev_sql_{ds}.json',[{k:r[k] for k in ('db','did','tid','q','sqls')} for r,_ in dev_rows(ds)])
