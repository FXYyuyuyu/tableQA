from pathlib import Path
import csv
H=Path(__file__).resolve().parent
def read(p):return list(csv.DictReader((H/(p+'.csv')).open()))
results={(r['ds'],r['method']):r for r in read('scores')}
ds=['sparc','cosql']
def vals(k):
    return [f"{100*int(results[d,k][m])/int(results[d,k][n]):.2f}" for d in ds for m,n in [('qm_hits','N'),('im_hits','D')]]
rows=[('base','Single sample','Single prediction'),('sc6','Repeated sampling (SC@6)','SQL text vote'),('raw6','Diverse candidates','SQL text vote'),('repair6',r'\quad + Database-guided repair','SQL text vote'),('select6',r'\quad + Execution-based selection','Execution evidence'),('press',r'\quad + Shared arbitration (PRESS-SQL)','Execution evidence')]
s=r"""\begin{table*}[t]
\centering\small
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llrrrr@{}}
\toprule
 & & \multicolumn{2}{c}{SParC} & \multicolumn{2}{c}{CoSQL}\\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Configuration & Decision rule & QM-TS & IM-TS & QM-TS & IM-TS\\
\midrule
"""
for k,m,v in rows:
    if k=='raw6':s+='\\midrule\n'
    values=vals(k)
    if k=='press':values=['\\textbf{'+x+'}' for x in values]
    s+=' & '.join([m,v]+values)+r'\\'+'\n'
s+=r"""\bottomrule
\end{tabular*}
\caption{Development results with Qwen3-8B (\%). The first two rows are sampling controls. The lower block starts with six diverse private chains and adds one component per row. All rows use the same submission checks.}
\label{tab:ablation}
\end{table*}

Under the same SQL text vote, replacing six samples of a single prompt with six diverse chains improves IM-TS by 5.21 points on SParC and 2.05 points on CoSQL.
With the same repair and execution-based selector, repeated sampling obtains IM-TS scores of 48.34\% and 38.91\%, compared with 54.98\% and 39.93\% for the six diverse chains.
After repair and execution-based selection, shared arbitration corrects three previously unsuccessful dialogues on SParC without losing any, and corrects six while losing one on CoSQL.
The paired 95\% bootstrap intervals for the IM-TS gains include zero on each split (SParC, $+0.71$ points $[0.00,1.66]$; CoSQL, $+1.71$ points $[0.00,3.41]$).
In an exploratory analysis pooling all 715 dialogues, the gain is $1.12$ points $[0.28,1.96]$.
We resample whole dialogues within each dataset, using the same draws for both systems and 100,000 replicates.
These intervals quantify variation across dialogues conditional on the observed predictions.
"""
(H/'ablation.tex').write_text(s)
c={(r['ds'],r['pool'],int(r['K'])):float(r['mean_subset_cov']) for r in read('coverage')}
a=r"""\begin{table}[t]
\centering\small
\begin{tabular}{crrrr}
\toprule
& \multicolumn{2}{c}{SParC} & \multicolumn{2}{c}{CoSQL}\\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
$k$ & Samples & Diverse & Samples & Diverse\\
\midrule
"""
for k in range(1,7):a+=' & '.join([str(k)]+[f'{c[d,p,k]:.2f}' for d in ds for p in ['sample_repaired','diverse_repaired']])+r'\\'+'\n'
a+=r"""\bottomrule
\end{tabular}
\caption{Mean TS coverage (\%) over all size-$k$ subsets of each repaired six-candidate pool, before arbitration.}
\label{tab:coverage}
\end{table}
"""
(H/'coverage.tex').write_text(a)
