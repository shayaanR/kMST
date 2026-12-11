"""Primal-dual growth and the manuscript's ordinary/attachment kernels.

Vertex sets are Python integer bitsets. Every historical component is retained;
the maximum kernel size is over the entire history, not just the final forest.
Event waiting times carry their derivative with respect to lambda. This permits
one-sided event ordering without selecting an arbitrary finite epsilon.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
import math
import sys
import numpy as np
import networkx as nx

sys.setrecursionlimit(max(20000, sys.getrecursionlimit()))
TOL = 2e-8


def vertices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length() - 1
        mask ^= bit


@dataclass
class Component:
    mask: int
    left: int = -1
    right: int = -1
    edge: int = -1
    neutral: bool = False
    potential: float = 0.0
    dual: float = 0.0
    birth: float = 0.0
    death: float = math.nan
    parent: int = -1


@dataclass
class Growth:
    graph: nx.Graph
    edges: list
    nodes: list[Component]
    lam: float
    interval: tuple
    trace: list
    kernel: list[int] = field(default_factory=list)
    max_kernel: int = 0

    def __post_init__(self):
        self.rebuild()

    def rebuild(self):
        self.attach = lru_cache(maxsize=None)(self._attach)
        self.kernel = []
        for s, rec in enumerate(self.nodes):
            if rec.left < 0:
                ker = rec.mask
            else:
                a, b = rec.left, rec.right
                u, v, _ = self.edges[rec.edge]
                if not (self.nodes[a].mask >> u & 1):
                    u, v = v, u
                an, bn = self.nodes[a].neutral, self.nodes[b].neutral
                if an and bn:
                    raise AssertionError('An edge cannot join two neutral components')
                if an:
                    ker = self.kernel[b]
                elif bn:
                    ker = self.kernel[a]
                else:
                    ker = self.attach(a, u) | self.attach(b, v)
            self.kernel.append(ker)
        self.max_kernel = max(map(int.bit_count, self.kernel), default=0)

    def _attach(self, s, w):
        rec = self.nodes[s]
        assert rec.mask >> w & 1
        ker = self.kernel[s]
        if ker >> w & 1:
            return ker
        a, b = rec.left, rec.right
        assert a >= 0
        u, v, _ = self.edges[rec.edge]
        if not self.nodes[a].mask >> u & 1:
            u, v = v, u
        if self.nodes[b].mask >> w & 1:
            a, b, u, v = b, a, v, u
        if not self.nodes[a].neutral:
            return ker | self.attach(a, w)
        # w is in the neutral child, which must be joined to the active one.
        return self.attach(a, w) | self.attach(a, u) | self.attach(b, v)

    def piece(self, s, a, b):
        return self.attach(s, a) | self.attach(s, b)

    def clone(self):
        return Growth(self.graph, self.edges, [replace(x) for x in self.nodes],
                      self.lam, self.interval, self.trace)

    def tree(self, mask=None):
        g = nx.Graph()
        g.add_nodes_from(self.graph if mask is None else vertices(mask))
        for rec in self.nodes:
            if rec.edge >= 0:
                u, v, c = self.edges[rec.edge]
                if mask is None or (mask >> u & 1 and mask >> v & 1):
                    g.add_edge(u, v, weight=c)
        return g

    def neutral_cover(self, s, selected):
        """Inclusion-maximal proper neutral records disjoint from selected."""
        cover = []
        stack = [s]
        while stack:
            i = stack.pop()
            rec = self.nodes[i]
            if i != s and rec.neutral and not rec.mask & selected:
                cover.append(i)
            elif rec.left >= 0:
                stack.extend((rec.right, rec.left))
        assert sum(self.nodes[i].mask.bit_count() for i in cover) == (
            self.nodes[s].mask & ~selected).bit_count()
        return cover


def primal_dual(graph, lam, side=1, track_interval=True):
    """Algorithm 1 with lexicographic (waiting time, side * slope, ID) order.

    Uses float64 arithmetic; invariants and independently recomputed edge loads
    are checked by the validator. This is not an exact-arithmetic certificate.
    """
    labels = sorted(graph)
    n, m = len(labels), graph.number_of_edges()
    assert labels == list(range(n)), 'Use consecutive, zero-based vertex IDs'
    edges = sorted((min(u,v), max(u,v), d['weight']) for u,v,d in graph.edges(data=True))
    eu = np.array([e[0] for e in edges], dtype=int)
    ev = np.array([e[1] for e in edges], dtype=int)
    slack = np.array([e[2] for e in edges], dtype=float)
    ds = np.zeros(m)
    owner = np.arange(n)
    active = np.zeros(2*n, dtype=bool)
    active[:n] = True
    budget = np.zeros(2*n); budget[:n] = lam
    db = np.zeros(2*n); db[:n] = 1
    dual = np.zeros(2*n)
    nodes = [Component(1 << v, potential=lam) for v in labels]
    # Online kernels are needed to monitor all stored components.
    run = Growth(graph, edges, nodes, lam, (-math.inf, math.inf), [])
    lower, upper, clock = -math.inf, math.inf, 0.0
    while np.any(active):
        a_ids = np.flatnonzero(active)
        left, right = owner[eu], owner[ev]
        rate = active[left].astype(int) + active[right].astype(int)
        rate[left == right] = 0
        e_ids = np.flatnonzero(rate)
        vals = np.concatenate((slack[e_ids] / rate[e_ids], budget[a_ids]))
        slopes = np.concatenate((ds[e_ids] / rate[e_ids], db[a_ids]))
        minimum = float(vals.min())
        if minimum < -TOL * 20:
            raise ArithmeticError(f'Negative waiting time: {minimum}')
        tied = np.flatnonzero(np.abs(vals-minimum) <= TOL)
        slope_min = np.min(side * slopes[tied])
        chosen = int(tied[np.flatnonzero(np.abs(side*slopes[tied]-slope_min) <= TOL)[0]])
        dt, derivative = float(vals[chosen]), float(slopes[chosen])
        if track_interval:
            diff, sd = vals-dt, slopes-derivative
            pos, neg = sd > TOL, sd < -TOL
            if np.any(pos): lower = max(lower, float(np.max(lam-diff[pos]/sd[pos])))
            if np.any(neg): upper = min(upper, float(np.min(lam-diff[neg]/sd[neg])))
        slack -= dt * rate
        ds -= derivative * rate
        budget[a_ids] -= dt
        db[a_ids] -= derivative
        dual[a_ids] += dt
        clock += dt
        if chosen >= len(e_ids):
            s = int(a_ids[chosen-len(e_ids)])
            active[s] = False
            nodes[s].neutral = True
            nodes[s].dual = float(dual[s])
            nodes[s].death = clock
            run.trace.append(('set', s, clock))
        else:
            e = int(e_ids[chosen]); a, b = int(left[e]), int(right[e])
            assert active[a] or active[b]
            new = len(nodes)
            val, slope = budget[a]+budget[b], db[a]+db[b]
            for old in (a,b):
                nodes[old].dual = float(dual[old])
                nodes[old].parent = new
                if not nodes[old].neutral: nodes[old].death = clock
            nodes.append(Component(nodes[a].mask | nodes[b].mask, a, b, e,
                                   potential=float(val), birth=clock))
            u, v, _ = edges[e]
            if not nodes[a].mask >> u & 1: u, v = v, u
            if nodes[a].neutral: ker = run.kernel[b]
            elif nodes[b].neutral: ker = run.kernel[a]
            else: ker = run.attach(a,u) | run.attach(b,v)
            run.kernel.append(ker)
            run.max_kernel = max(run.max_kernel, ker.bit_count())
            active[a] = active[b] = False; active[new] = True
            budget[new], db[new] = val, slope
            owner[list(vertices(nodes[new].mask))] = new
            run.trace.append(('edge', e, clock))
    run.interval = lower, upper
    return run


def threshold(graph, k, stats=None):
    """Bracket a small/large transition, then verify both symbolic sides.

    Each run supplies the interval of validity of its affine event sequence.
    Probe a relevant endpoint of that interval, rather than treating the
    numerically last bisection point as a threshold. Bracketing needs different
    endpoint outcomes, not a global monotonicity assumption.
    """
    n = len(graph)
    positive = [d['weight'] for _,_,d in graph.edges(data=True) if d['weight'] > 0]
    lo, hi = min(positive)/(4*n), n*max(positive)+1
    calls = 0
    for _ in range(90):
        mid = (lo+hi)/2
        probe = primal_dual(graph, mid); calls += 1
        big = probe.max_kernel >= k
        candidate = probe.interval[0 if big else 1]
        if math.isfinite(candidate) and lo-TOL <= candidate <= hi+TOL:
            small = primal_dual(graph, candidate, -1)
            large = primal_dual(graph, candidate, 1); calls += 2
            if small.max_kernel < k <= large.max_kernel:
                if stats is not None: stats['pd_calls'] = stats.get('pd_calls',0)+calls
                return small, large
        if big: hi = mid
        else: lo = mid
        if hi-lo < 1e-12:
            break
    raise ArithmeticError(f'Could not certify a threshold bracket for n={n}, k={k}')
