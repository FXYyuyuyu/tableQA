from devrows import *
def records(name):return list(csv.DictReader((H/f'{name}.csv').open()))
panels=records('strata')
tex=[r"""% Requires booktabs
\begin{table*}[t]
\centering
\small
\caption{Development QM-TS (\%) by turn depth and reference SQL hardness with Qwen3-8B. Six uses six private chains with repair and execution-based selection.}
\label{tab:press-depth-hardness}
\begin{tabular}{lrrrrrrrr}
\toprule
 & \multicolumn{4}{c}{SParC} & \multicolumn{4}{c}{CoSQL}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Group & $N$ & Base & Six & PRESS-SQL & $N$ & Base & Six & PRESS-SQL \\"""] 
for by,labels in [('depth',['Turn 1','Turn 2','Turn 3',r'Turn $\geq 4$']),('hardness',['Easy','Medium','Hard','Extra hard'])]:
    tex.append(r'\midrule')
    for j,title in enumerate(labels):
        cells=[title]
        for ds in ['sparc','cosql']:
            r=[x for x in panels if x['ds']==ds and x['by']==by][j]
            vals=[float(r[a]) for a in ['Base','Six','PRESS']]
            cells+=[r['N']]+[r'\textbf{%.2f}'%v if v==max(vals) else '%.2f'%v for v in vals]
        tex.append(' & '.join(cells)+r' \\')
tex+=[r'\bottomrule',r'\end{tabular}',r'\end{table*}']
(H/'breakdown.tex').write_text('\n'.join(tex)+'\n')
