import itertools
import random
import networkx as nx
import pytest

from kmst.core import primal_dual, vertices
from kmst.selection import pick
from kmst.solver import solve, cost, validate_tree, audit_growth


def exact_optimum(g,k):
    return min((cost(nx.minimum_spanning_tree(g.subgraph(v),weight='weight'))
                for v in itertools.combinations(g,k)
                if nx.is_connected(g.subgraph(v))),default=float('inf'))


@pytest.mark.parametrize('seed',range(120))
def test_against_exhaustive_optimum(seed):
    rng=random.Random(seed)
    n=rng.randint(4,8)
    g=nx.Graph(); g.add_nodes_from(range(n))
    for u,v in itertools.combinations(range(n),2):
        if rng.random()<0.5 or v==u+1:
            g.add_edge(u,v,weight=rng.randint(0,25))
    for k in range(1,n+1):
        t=solve(g,k,audit=True)
        validate_tree(g,t,k)
        opt=exact_optimum(g,k)
        assert opt <= cost(t) <= 2*opt, (seed,k,cost(t),opt)


@pytest.mark.parametrize('seed',range(12))
def test_pick_and_neutral_boundary_lemma(seed):
    rng=random.Random(seed)
    g=nx.complete_graph(7)
    for _,_,d in g.edges(data=True): d['weight']=rng.randint(1,35)
    run=primal_dual(g,5.5)
    audit_growth(run)
    forest=run.tree()
    for s,rec in enumerate(run.nodes):
        for a,b in itertools.product(vertices(rec.mask),repeat=2):
            piece=run.piece(s,a,b)
            for quota in range(1,piece.bit_count()+1):
                selected,v=pick(run,s,a,b,quota,forest)
                assert selected.bit_count()==quota and selected >> a & 1
                assert selected >> v & 1 and not selected & ~piece
                tree=run.tree(selected)
                assert nx.is_tree(tree)
                for u,U in enumerate(run.nodes):
                    if U.mask & ~rec.mask or U.mask >> v & 1:
                        continue
                    if selected & U.mask:
                        assert not run.kernel[u] & ~selected
                    if u != s and U.neutral:
                        boundary=sum(bool(U.mask >> x & 1)!=bool(U.mask >> y & 1)
                                     for x,y in tree.edges())
                        boundary += bool(U.mask >> a & 1) # incoming edge
                        assert boundary != 1


def test_disconnected_and_zero_cost():
    g=nx.Graph(); g.add_nodes_from(range(8))
    g.add_weighted_edges_from([(0,1,0),(1,2,0),(3,4,4),(4,5,3)])
    assert cost(solve(g,3))==0
    assert solve(g,4) is None
    assert solve(g,9) is None
    with pytest.raises(ValueError): solve(g,0)


def test_simultaneous_merge_refinements():
    import json
    from pathlib import Path
    from kmst.core import threshold
    from kmst.selection import transition,construct
    fixture=json.loads((Path(__file__).parent/'fixtures/simultaneous_merges.json').read_text())
    g=nx.Graph(); g.add_nodes_from(range(fixture['n']))
    g.add_weighted_edges_from(fixture['edges']); k=fixture['k']
    small,large=threshold(g,k)
    assert {r.mask for r in small.nodes}!={r.mask for r in large.nodes}
    small,large,B,change,_=transition(small,large,k)
    assert small.max_kernel<k<=large.max_kernel
    assert change[0]=='II'
    tree,run,S2,v=construct(small,large,B,change,k)
    validate_tree(g,tree,k); audit_growth(run)
    assert cost(tree)<=2*(run.lam*k-run.nodes[S2].potential)+1e-6

