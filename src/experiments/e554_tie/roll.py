"""Roll the e553 representative selection policy under an exact-tie gate."""
from pathlib import Path
import os
dir554=Path(__file__).resolve().parent
source=dir554.parent/'e553_direct'
os.environ['CHOOSE']='1'
src=(source/'run.py').read_text().replace('H=Path(__file__).resolve().parent','H=source')
src=src.replace("D=H/'choose' if choose else H","D=dir554")
src=src.replace("str(H/'generate.py')","str(D/'generate.py')")
src=src.replace("    for n in range(7):","""    gates=read(E/'e552_scale'/f'sites_8_{ds}.json')
    assert gates.keys()==calls.keys()
    calls={k:c for k,c in calls.items() if len(set(gates[k]['sizes']))==1}
    for n in range(7):""")
__file__=str(source/"run.py")
exec(src)
