import sys
from manifest import OUT,OLD,ids
frozen_followups=sys.argv[1:]==['fixed-followups']
sys.path.insert(0,str(OLD))
import first_eval
if __name__=='__main__':first_eval.main(OUT,ids,closed=not frozen_followups,paired_control=True)
