from recover import OUT,OLD,BASE,g
import shutil
g.OUT=OUT
if __name__=='__main__':
    folder=OUT/'evaluation'
    folder.mkdir(exist_ok=True)
    if not (folder/'work_cache.pkl').exists():
        shutil.copy2(BASE/'evaluation/work_cache.pkl',folder/'work_cache.pkl')
    path=BASE/'run_eval.py'
    exec(compile(path.read_text(),str(path),'exec'),globals())
