"""Sections 6.1--6.3: elementary tie changes, pick, and containing sets."""
from __future__ import annotations
import networkx as nx
from .core import Growth, TOL, vertices


class TransitionError(RuntimeError):
    pass


def tight_alternatives(run):
    """Alternative tight edges, grouped by their lowest common merge."""
    alternatives = {}
    for e, (u,v,c) in enumerate(run.edges):
        load = sum(r.dual for r in run.nodes if bool(r.mask >> u & 1) != bool(r.mask >> v & 1))
        if abs(c-load) > TOL * 100:
            continue
        ancestors = set()
        i = u
        while i >= 0:
            ancestors.add(i); i = run.nodes[i].parent
        i = v
        while i >= 0 and i not in ancestors:
            i = run.nodes[i].parent
        if i >= 0 and run.nodes[i].edge != e:
            alternatives.setdefault(i, []).append(e)
    return alternatives


def transition(small, large, k):
    """Find a verified elementary Case I/II pair at the threshold.

    First declare exhausted children neutral before their tied merge, provided
    its other child is active. Each edit is a valid event order and preserves
    the forest and dual vector. Retain the first edit that makes *all* stored
    kernels small. Tight-edge exchanges are considered when needed. Failure is
    explicit: no heuristic tree is substituted for the manuscript algorithm.
    """
    work = large.clone()
    edits = 0
    for p, parent in enumerate(work.nodes):
        if parent.left < 0:
            continue
        children = [parent.left, parent.right]
        children.sort(key=lambda s: (-work.kernel[s].bit_count(), s))
        for x in children:
            other = parent.right if x == parent.left else parent.left
            rec = work.nodes[x]
            if rec.neutral or work.nodes[other].neutral:
                continue
            if abs(rec.potential-rec.dual) > TOL * 20:
                continue
            before = work.clone()
            rec.neutral = True
            work.rebuild(); edits += 1
            if work.max_kernel < k:
                changed = [i for i in range(len(work.nodes))
                           if work.kernel[i].bit_count() < k <= before.kernel[i].bit_count()]
                assert changed
                return work, before, changed[0], ('I', x), edits
    # Some transitions require changing a tied edge, rather than a set event.
    # Index tight edges by the historical merge that first connected endpoints.
    alternatives = tight_alternatives(work)
    # Use the exact small-side edge where available, then deterministic IDs.
    target = {r.mask: r.edge for r in small.nodes if r.edge >= 0}
    seen = set()
    while True:
        key = tuple(r.edge for r in work.nodes)
        if key in seen: break
        seen.add(key)
        score = sum(max(0, x.bit_count()-k+1) for x in work.kernel)
        best = None
        for p, choices in alternatives.items():
            wanted = target.get(work.nodes[p].mask, -1)
            for e in sorted(choices, key=lambda e: (e != wanted, e)):
                if e == work.nodes[p].edge: continue
                trial = work.clone(); trial.nodes[p].edge = e; trial.rebuild()
                if trial.max_kernel < k:
                    changed = [i for i in range(len(work.nodes))
                               if trial.kernel[i].bit_count() < k <= work.kernel[i].bit_count()]
                    return trial, work, changed[0], ('II', p), edits+1
                newscore = sum(max(0, x.bit_count()-k+1) for x in trial.kernel)
                if newscore < score and (best is None or newscore < best[0]):
                    best = newscore, trial
        if best is None: break
        work = best[1]; edits += 1
    # Equal-time merges can have different binary refinements on the two sides.
    # A pivot that is unavailable in the large-side history may be available in
    # the small-side history. Search that history without assuming the families
    # coincide. Every accepted pair still differs by exactly one allowed edit.
    for x, rec in enumerate(small.nodes):
        if not rec.neutral or rec.parent < 0:
            continue
        if abs(rec.death-small.nodes[rec.parent].birth) > TOL * 100:
            continue
        trial = small.clone(); trial.nodes[x].neutral = False; trial.rebuild()
        if trial.max_kernel >= k:
            B = next(i for i in range(len(trial.nodes)) if trial.kernel[i].bit_count() >= k)
            return small, trial, B, ('I',x), edits+1
    for p, choices in tight_alternatives(small).items():
        for e in choices:
            trial = small.clone(); trial.nodes[p].edge = e; trial.rebuild()
            if trial.max_kernel >= k:
                B = next(i for i in range(len(trial.nodes)) if trial.kernel[i].bit_count() >= k)
                return small, trial, B, ('II',p), edits+1
    raise TransitionError(f'No elementary transition found for n={len(work.graph)}, k={k}, lambda={work.lam}')


def pick(run: Growth, s, a, b, r, forest=None):
    """Algorithm 2, returning (selected vertex mask, analysis vertex)."""
    if forest is None: forest = run.tree()
    piece = run.piece(s,a,b)
    assert 1 <= r <= piece.bit_count()
    if r == piece.bit_count():
        return piece, b
    ka = run.attach(s,a)
    if not ka >> b & 1:
        cover = run.neutral_cover(s,ka)
        neutral = next(i for i in cover if run.nodes[i].mask >> b & 1)
        mask = run.nodes[neutral].mask
        path = nx.shortest_path(forest,a,b)
        j = next(j for j,v in enumerate(path) if mask >> v & 1)
        x,z = path[j-1],path[j]
        first, second = (s,a,x), (neutral,z,b)
    else:
        rec = run.nodes[s]
        A,D = rec.left, rec.right
        assert A >= 0
        u,d,_ = run.edges[rec.edge]
        if not run.nodes[A].mask >> u & 1: u,d = d,u
        if not run.nodes[A].mask >> a & 1: A,D,u,d = D,A,d,u
        if run.nodes[D].neutral:
            assert run.piece(A,a,b) == piece
            return pick(run,A,a,b,r,forest)
        first, second = (A,a,u), (D,d,d)
    p1,p2 = run.piece(*first),run.piece(*second)
    assert not p1 & p2 and p1 | p2 == piece
    if r <= p1.bit_count():
        return pick(run,*first,r,forest)
    rest,v = pick(run,*second,r-p1.bit_count(),forest)
    return p1 | rest,v


def construct(small, large, B, change, k):
    ancestors = []
    s = B
    while s >= 0:
        ancestors.append(s); s = small.nodes[s].parent
    S2 = max(ancestors, key=lambda s: (small.nodes[s].potential,-s))
    base = small
    kind, changed = change
    attachment_vertex = None
    if kind == 'I':
        attachment_vertex = next(vertices(small.kernel[changed]))
        containing = small.attach(S2,attachment_vertex)
        larger = small.tree(containing)
    elif large.kernel[S2].bit_count() >= k:
        larger = nx.compose(small.tree(small.kernel[S2]),large.tree(large.kernel[S2]))
    else:
        base = large
        attachment_vertex = next(vertices(base.kernel[B]))
        larger = base.tree(base.attach(S2,attachment_vertex))
    core = base.kernel[S2]
    assert 0 < core.bit_count() < k <= larger.number_of_nodes()
    forest = base.tree()
    cover = base.neutral_cover(S2,core)
    group = {v:-1 for v in vertices(core)}
    for N in cover:
        group.update({v:N for v in vertices(base.nodes[N].mask)})
    quotient = {}
    for u,v,d in larger.edges(data=True):
        x,y=group[u],group[v]
        if x != y:
            quotient.setdefault(x,[]).append((y,u,v,d['weight']))
            quotient.setdefault(y,[]).append((x,v,u,d['weight']))
    assert set(quotient) == {-1} | {group[v] for v in larger if group[v] != -1}
    assert all(len(e) <= 2 for e in quotient.values()), 'Quotient is not a path/cycle'
    selected = base.tree(core)
    remaining = k-core.bit_count()
    current = -1
    entry = sorted(quotient[-1],key=lambda z:(z[0],z[1],z[2]))[0]
    visited = {-1}
    while True:
        N,h,a,cost = entry
        assert N not in visited
        visited.add(N)
        outgoing = [e for e in quotient[N] if not (e[0]==current and e[1]==a and e[2]==h)]
        assert len(outgoing) <= 1
        if outgoing:
            b = outgoing[0][1]
        else:
            assert attachment_vertex is not None
            b = attachment_vertex
        piece = base.piece(N,a,b)
        actual = sum(1 << v for v in larger if group[v] == N)
        assert piece == actual, 'Outside portion is not the prescribed attachment kernel'
        if piece.bit_count() >= remaining:
            mask,v = pick(base,N,a,b,remaining,forest)
            selected = nx.compose(selected,base.tree(mask))
            selected.add_edge(h,a,weight=cost)
            break
        selected = nx.compose(selected,base.tree(piece))
        selected.add_edge(h,a,weight=cost)
        remaining -= piece.bit_count()
        assert outgoing
        current,entry = N,outgoing[0]
    assert selected.number_of_nodes() == k and nx.is_tree(selected)
    return selected,base,S2,v

