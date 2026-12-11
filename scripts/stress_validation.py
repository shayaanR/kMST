"""Repeat the seeded structural/dual stress validation used for this release."""
from pathlib import Path
import sys
import random
import itertools
import json
import time
import networkx as nx

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from kmst.solver import solve,validate_tree

start=time.perf_counter();stats={};count=0
for seed in range(1000,1600):
    rng=random.Random(seed);n=rng.randint(5,16)
    g=nx.Graph();g.add_nodes_from(range(n))
    for u,v in itertools.combinations(range(n),2):
        if rng.random()<.35 or v==u+1:g.add_edge(u,v,weight=rng.randint(0,25))
    for k in sorted(set([2,n//3,n//2,n-1])):
        tree=solve(g,k,stats,audit=True)
        validate_tree(g,tree,k);count+=1
result=dict(seed_first=1000,seed_last=1599,graphs=600,cases=count,
            seconds=time.perf_counter()-start,stats=stats)
(ROOT/'results/stress_validation.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
