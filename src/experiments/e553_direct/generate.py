from pathlib import Path
import sys
D=Path(__file__).resolve().parent
A=D.parent/'e548b_public_context'
sys.path.insert(0,str(A))
src=(A/'run548.py').read_text()
src=src[:src.index('prior=g.read')]+"""prior=g.read(D/f'prior_{ds}.json')
cache=g.read(D/f'cache_{ds}.json')
"""+src[src.index('questions={}'):].replace('g.native.HERE=H','g.native.HERE=D').replace("(H/'requests'","(D/'requests'").replace("('minimal','witness')","('witness',)").replace("H/f'calls{n}_{ds}.json'","D/f'new_{ds}.json'")
import os
if os.environ.get('CHOOSE')=='1':
    src=src.replace("D/f'prior_", "D/'choose'/f'prior_").replace("D/f'cache_", "D/'choose'/f'cache_").replace("D/f'new_","D/'choose'/f'new_")
exec(src)
