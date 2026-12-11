"""Regenerate figures, tables, and summaries from verified saved results."""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
import sys
import math
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kmst.io import read_graph
from kmst.solver import validate_tree,cost
import networkx as nx

CATEGORIES=['regular','dense','sparse','grid']


def tex(text):
    return str(text).replace('_',r'\_')


def main():
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    rows=[]
    for r in manifest:
        path=ROOT/'results/raw'/f'{r["graph"]}_k{r["k"]}.json'
        if not path.exists(): raise RuntimeError(f'Missing result: {path.name}')
        result=json.loads(path.read_text())
        if result['status']!='ok': raise RuntimeError(f'Failed result: {path.name}')
        assert all(result[key]==value for key,value in r.items())
        graph_path=ROOT/'data/graphs'/r['filename']
        assert hashlib.sha256(graph_path.read_bytes()).hexdigest()==r['graph_sha256']
        graph=read_graph(graph_path)
        tree=nx.Graph(); tree.add_nodes_from(result['vertices'])
        tree.add_weighted_edges_from(result['edges'])
        validate_tree(graph,tree,r['k'])
        assert cost(tree)==result['cost']
        assert r['optimum']<=result['cost']<=2*r['optimum']
        result['ratio']=result['cost']/r['optimum']
        rows.append(result)
    assert len(rows)==196
    implementation_hash=hashlib.sha256(b''.join(p.read_bytes() for p in sorted((ROOT/'kmst').glob('*.py')))).hexdigest()
    assert {r['code_sha256'] for r in rows}=={implementation_hash}, 'Results mix implementations or do not match current code'
    columns=['category','graph','n','m','k','optimum','cost','ratio','seconds',
             'optimum_source',
             'optimum_source_sha256','graph_sha256','code_sha256']
    with (ROOT/'results/results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore')
        writer.writeheader(); writer.writerows(rows)
    groups={c:[r for r in rows if r['category']==c] for c in CATEGORIES}
    summary=[]
    for c,rr in groups.items():
        summary.append(dict(category=c,graphs=len({r['graph'] for r in rr}),cases=len(rr),
                            mean_ratio=st.mean(r['ratio'] for r in rr),
                            median_ratio=st.median(r['ratio'] for r in rr),
                            max_ratio=max(r['ratio'] for r in rr),
                            optimal=sum(r['cost']==r['optimum'] for r in rr),
                            median_seconds=st.median(r['seconds'] for r in rr),
                            max_seconds=max(r['seconds'] for r in rr)))
    (ROOT/'results/summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plt.rcParams.update({'font.family':'serif','font.size':8,'axes.titlesize':9,
                         'axes.labelsize':8,'legend.fontsize':6.2,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    figures=ROOT/'figures'; figures.mkdir(parents=True,exist_ok=True)
    ymax=max(r['ratio'] for r in rows)
    top=math.ceil((ymax+0.025)*10)/10
    for metric,filename in [('ratio','ratios'),('seconds','runtimes')]:
        fig,axes=plt.subplots(2,2,figsize=(7,5.5),layout='constrained')
        for index,(ax,c) in enumerate(zip(axes.flat,CATEGORIES)):
            for j,name in enumerate(dict.fromkeys(r['graph'] for r in groups[c])):
                rr=sorted((r for r in groups[c] if r['graph']==name),key=lambda r:r['k'])
                ax.plot([r['k']/r['n'] for r in rr],[r[metric] for r in rr],
                        marker=['o','s','^','D','v','P','X','*'][j],markersize=2.7,
                        linewidth=0.85,label=name)
            ax.set_title(f'({chr(97+index)}) {c.title()} graphs')
            ax.set_xlabel(r'$k\,/\,|V|$')
            ax.set_ylabel('Ratio' if metric=='ratio' else 'Runtime (seconds)')
            ax.set_xlim(-0.01,1.01)
            ax.set_xticks(np.linspace(0,1,6))
            if metric=='ratio':
                ax.set_ylim(0.985,top)
                ax.axhline(1,color='0.35',linewidth=.6,linestyle='--')
            else: ax.set_yscale('log')
            ax.grid(alpha=.18,linewidth=.5)
            ax.legend(loc='best',framealpha=.9,ncol=2 if c=='grid' else 1)
        fig.savefig(figures/f'{filename}.pdf',bbox_inches='tight')
        fig.savefig(figures/f'{filename}.png',dpi=220,bbox_inches='tight')
        plt.close(fig)
    appendix=r'''% Generated from verified raw results.
\clearpage
\begin{appendices}
\titleformat{\section}{\normalfont\Large\bfseries}{Appendix \thesection:}{1em}{}
\section{Data Tables for Experiment Results}
\label{app:data-tables}
The tables give the optimal value, the algorithm's approximate value, their
ratio, and the running time for each tested instance. Here $k$ is the number
of vertices. Times are in minutes:seconds and measure a complete solver call,
including recursive calls, but excluding graph loading and result output.
Ratios are rounded to four decimal places.
'''
    for c,rr in groups.items():
        appendix+=rf'''
\begingroup
\small\setlength{{\tabcolsep}}{{4pt}}
\begin{{longtable}}{{lrrrrrrr}}
\caption{{Experimental Results for {c.title()} Graphs}}\label{{tab:new-{c}}}\\
\toprule
Graph & Vertices & Edges & $k$ & \shortstack{{Optimal\\Value}} & \shortstack{{2-\\Approximation}} & Ratio & Time\\
\midrule
\endfirsthead
\multicolumn{{8}}{{c}}{{Table \thetable\ continued}}\\
\toprule
Graph & Vertices & Edges & $k$ & \shortstack{{Optimal\\Value}} & \shortstack{{2-\\Approximation}} & Ratio & Time\\
\midrule
\endhead
\midrule\multicolumn{{8}}{{r}}{{Continued on next page}}\\
\endfoot
\bottomrule
\endlastfoot
'''
        for i,r in enumerate(rr):
            row_end = r'\\*' if i < 2 or len(rr)-3 <= i < len(rr)-1 else r'\\'
            tenths=round(r['seconds']*10)
            minutes,remainder=divmod(tenths,600)
            runtime=f'{minutes:02d}:{remainder/10:04.1f}'
            appendix+=f"{tex(r['graph'])} & {r['n']} & {r['m']} & {r['k']} & {r['optimum']} & {r['cost']} & {r['ratio']:.4f} & {runtime} {row_end}\n"
        appendix+='\\end{longtable}\n\\endgroup\n'
    appendix+=r'''
\end{appendices}
'''

    aggregate=dict(cases=len(rows), optimal=sum(r['cost']==r['optimum'] for r in rows),
                   mean_ratio=st.mean(r['ratio'] for r in rows),
                   median_ratio=st.median(r['ratio'] for r in rows),
                   max_ratio=max(r['ratio'] for r in rows),
                   total_seconds=sum(r['seconds'] for r in rows))
    (ROOT/'results/aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    preamble=r'\documentclass[11pt]{article}'+'\n'+r'\usepackage[letterpaper,margin=1in]{geometry}'+'\n'+r'\usepackage{amsmath,booktabs,longtable,titlesec}'+'\n'+r'\usepackage[titletoc,title]{appendix}'+'\n'+r'\begin{document}'+'\n'
    (ROOT/'results/tables.tex').write_text(preamble+appendix+r'\end{document}'+'\n')
    print(json.dumps(aggregate,indent=2))


if __name__=='__main__': main()
