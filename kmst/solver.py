"""Recursive algorithm of Section 7, with independently checked outputs."""
from __future__ import annotations
import networkx as nx
from .core import threshold, vertices, TOL
from .selection import transition, construct


def cost(tree):
    return sum(d['weight'] for _,_,d in tree.edges(data=True))


def validate_tree(graph, tree, k):
    assert len(tree) == k and nx.is_tree(tree)
    assert set(tree) <= set(graph)
    for u,v,d in tree.edges(data=True):
        assert graph.has_edge(u,v) and d['weight'] == graph[u][v]['weight']


def audit_growth(run):
    """Recompute dual feasibility from the retained history."""
    selected = {r.edge for r in run.nodes if r.edge >= 0}
    for i,(u,v,c) in enumerate(run.edges):
        load = sum(r.dual for r in run.nodes if bool(r.mask >> u & 1) != bool(r.mask >> v & 1))
        assert load <= c + TOL * 100, (u,v,c,load)
        if i in selected: assert abs(load-c) <= TOL * 100, (i,c,load)
    internal = []
    for r in run.nodes:
        children_sum = 0 if r.left < 0 else internal[r.left]+internal[r.right]
        assert abs(run.lam*r.mask.bit_count()-children_sum-r.potential) <= TOL * 1000
        internal.append(children_sum+r.dual)
        assert r.dual >= -TOL * 100
        assert r.dual <= r.potential + TOL * 100
        if r.neutral: assert abs(r.dual-r.potential) <= TOL * 100


def solve(graph, k, stats=None, audit=False, depth=0):
    if stats is None: stats = {}
    stats['calls'] = stats.get('calls',0)+1
    stats['max_depth'] = max(depth,stats.get('max_depth',0))
    if k < 1: raise ValueError('k must be positive')
    if len(graph) < k: return None
    if any(d['weight'] < 0 for _,_,d in graph.edges(data=True)):
        raise ValueError('Edge weights must be nonnegative')
    if k == 1:
        return graph.subgraph([min(graph)]).copy()
    components = list(nx.connected_components(graph))
    if len(components)>1:
        answers = [solve(graph.subgraph(s).copy(),k,stats,audit,depth+1)
                   for s in components if len(s)>=k]
        return min(answers,key=cost) if answers else None
    if len(graph)==k:
        return nx.minimum_spanning_tree(graph,weight='weight')
    zero = nx.Graph(); zero.add_nodes_from(graph)
    zero.add_edges_from((u,v) for u,v,d in graph.edges(data=True) if d['weight']==0)
    for cc in nx.connected_components(zero):
        if len(cc)>=k:
            root = min(cc)
            chosen = [root]+[v for _,v in list(nx.bfs_edges(zero,root))[:k-1]]
            return nx.minimum_spanning_tree(graph.subgraph(chosen),weight='weight')
    labels = sorted(graph)
    mapping = {v:i for i,v in enumerate(labels)}
    local = nx.relabel_nodes(graph,mapping,copy=True)
    small,large = threshold(local,k,stats)
    small,large,B,change,edits = transition(small,large,k)
    stats['tie_edits'] = stats.get('tie_edits',0)+edits
    stats['case_'+change[0]] = stats.get('case_'+change[0],0)+1
    candidate,run,S2,v = construct(small,large,B,change,k)
    bound = 2*(run.lam*k-run.nodes[S2].potential)
    if cost(candidate) > bound + TOL*1000:
        raise AssertionError(f'Theorem 2 failed: cost {cost(candidate)}, bound {bound}')
    if audit: audit_growth(run)
    eligible = [i for i,r in enumerate(run.nodes)
                if r.mask.bit_count()>=k and r.potential>run.nodes[S2].potential+TOL*100]
    qualifying = set(eligible)
    maximal=[]
    for i in eligible:
        p = run.nodes[i].parent
        while p >= 0 and p not in qualifying: p = run.nodes[p].parent
        if p < 0: maximal.append(i)
    for i in maximal:
        subset = list(vertices(run.nodes[i].mask))
        assert len(subset)<len(local)
        child = solve(local.subgraph(subset).copy(),k,stats,audit,depth+1)
        if child is not None and cost(child)<cost(candidate): candidate=child
    validate_tree(local,candidate,k)
    return nx.relabel_nodes(candidate,{i:v for i,v in enumerate(labels)},copy=True)
