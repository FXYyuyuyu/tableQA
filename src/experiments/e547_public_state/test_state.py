from generate547 import *
from state547 import parts,transition,build

def part(s):return parts('sparc','flight_2',s)
x=part('select a.airline from airlines a where a.uid = 5 or a.uid = 6')
y=part('select airline from airlines where uid=6 or uid=5')
assert x==y and 'unresolved_sql' not in x,(x,y)
z=part('select airline from airlines where uid=6 and uid=5')
assert x['where']!=z['where']
t=transition(x,x,z)
assert list(t['disputed_values_A_B'])==['where']
assert list(transition(x,z,z)['shared_changes'])==['where']
assert 'unresolved_sql' in part('select 1 union select 2')
o=build('sparc','flight_2',['select airline from airlines where uid<4','select airline from airlines where uid<3'],g)
assert o['observations'][0]['excess_row_count']==1
print('OK')
