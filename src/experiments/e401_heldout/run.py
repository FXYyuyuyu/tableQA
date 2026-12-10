"""Use e400 prompts and both independent trajectory arms on the frozen manifest."""
import sys
from manifest import OUT,OLD,ids
sys.path.insert(0,str(OLD))
import generate
import closed
if __name__=='__main__':
    ds=sys.argv[1]
    generate.main(ds,OUT,ids)
    for arm in ('control','schema'):
        closed.main(ds,OUT,ids,arm,assert_control=False)
