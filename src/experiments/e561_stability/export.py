"""Instrument verified e552 request reconstruction without writing to old runs."""
from pathlib import Path
import sys
base=Path(__file__).resolve().parent
ds=sys.argv[1]
sys.argv=['public.py','8',ds,'1']
source=(base.parent/'e552_scale/public.py').read_text()
source=source.replace('    record=g.read(path)',"""    g.write(H/(ds+'_'+self.key+'.json'),dict(messages=messages,budget=budget,think=kwargs['think']))
    record=g.read(path)""")
exec(compile(source,'verified_public.py','exec'))
