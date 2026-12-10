import shutil
from launch import OUT,OLD,g
if __name__=='__main__':
    folder=OUT/'evaluation'
    folder.mkdir(exist_ok=True)
    if not (folder/'work_cache.pkl').exists():
        shutil.copy2(OLD/'evaluation/work_cache.pkl',folder/'work_cache.pkl')
    path=OLD/'run_eval.py'
    exec(compile(path.read_text(),str(path),'exec'),globals())
