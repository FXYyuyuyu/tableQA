from devrows import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'pdf.fonttype':42})
rows=list(csv.DictReader((H/'strata.csv').open()))
fig,axes=plt.subplots(2,2,figsize=(8,5.7),sharey='row')
for i,group in enumerate(('depth','hardness')):
    for j,ds in enumerate(('sparc','cosql')):
        ax=axes[i,j];rs=[r for r in rows if r['ds']==ds and r['by']==group]
        for method,name,col,ls,mark in [('Base','Base','#636875','--','s'),('Six','Six private chains','#076784','-','o'),('PRESS','PRESS-SQL','#ba4318','-','^')]:
            ax.plot(range(4),[float(r[method]) for r in rs],ls,marker=mark,label=name,color=col,lw=1.5,ms=6 if method=='Six' else 4.6)
        labels=['Turn 1','Turn 2','Turn 3','Turn ≥4'] if not i else ['Easy','Medium','Hard','Extra hard']
        ax.set_xticks(range(4));ax.set_xticklabels([f"{label}\n(n={r['N']})" for label,r in zip(labels,rs)])
        ax.set_xlim(-.26,3.3);ax.set_ylim((50,85) if not i else (15,90))
        ax.spines['top'].set_visible(False);ax.spines['right'].set_visible(False)
        ax.grid(axis='y',alpha=.24);ax.set_axisbelow(True)
        if not i:ax.set_title(['SParC','CoSQL'][j],weight='bold')
        if not j:ax.set_ylabel('QM-TS (%)')
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,0,1,.94))
for ext in ['pdf','png']:fig.savefig(H/('breakdown.'+ext),dpi=250,bbox_inches='tight')
