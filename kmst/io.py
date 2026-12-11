from pathlib import Path
import networkx as nx


def read_graph(path):
    lines=Path(path).read_text().splitlines()
    n,m=int(lines[0]),int(lines[1])
    g=nx.Graph(); g.add_nodes_from(range(n))
    for line in lines[2:]:
        if line.strip():
            u,v,w=map(int,line.split()); g.add_edge(u-1,v-1,weight=w)
    assert len(g)==n and g.number_of_edges()==m
    return g
