# kMST

Python implementation and computational experiments for **Revisiting Garg's
2-Approximation Algorithm for the k-MST Problem in Graphs**.

Given an undirected graph with nonnegative edge costs and a target `k`, the
solver returns a tree containing exactly `k` vertices. It implements the
primal-dual growth, ordinary and attachment kernels, elementary tie transitions,
four-argument `pick` procedure, and recursive induced subproblems described in
the manuscript.

## Quick start

Use Python 3.12 and run these commands from the repository directory. The data
downloader can use system `curl` as a certificate-verifying fallback.

```sh
git clone https://github.com/shayaanR/kMST.git
cd kMST
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest tests -q
python scripts/fetch_data.py
python scripts/verify_saved_results.py
python scripts/make_report.py
```

The data download verifies fixed SHA-256 hashes. The saved benchmark results
are already included, so checking them and regenerating the figures does not
require rerunning the solver on all instances.

To collect fresh results in a separate directory:

```sh
python scripts/run_benchmarks.py --results-dir tmp/fresh-run
```

The full benchmark suite took approximately 23 minutes on an Apple M3 Pro with
18 GiB of memory. Runtime includes the complete solver call and its internal
checks; graph loading and result output are excluded. Each saved runtime is a
single sequential wall-clock measurement.

To run one case, add `--graph g400-4-01 --k 3`. The runner resumes completed
cases in its selected output directory. With no `--results-dir`, it uses the
included `results/` directory and skips the completed benchmark cases.

## Using the solver

```python
import networkx as nx
from kmst.solver import solve, cost

graph = nx.Graph()
graph.add_weighted_edges_from([(0, 1, 2), (1, 2, 1), (0, 2, 4), (2, 3, 3)])
tree = solve(graph, k=3, audit=True)
print(sorted(tree.nodes), cost(tree))
```

Use integer vertex labels and an edge attribute named `weight`. Saved benchmark
trees use zero-based vertex IDs; add one to match the original input files.
If no connected component has at least `k` vertices, the solver returns `None`.

## Benchmarks and results

The suite contains 17 KCTLIB graphs and 196 graph-cardinality pairs: 43 regular,
33 dense, 22 sparse, and 98 grid cases. The input files are downloaded from
[jcj59/kMST](https://github.com/jcj59/kMST), pinned to commit
`9b241450d691bd877c3cc6361af6393dc12b5901`. Reference optimal values come from
the [benchmark authors' published archive](https://tcs.uni-osnabrueck.de/research/kct).
The benchmark convention counts edges (`K`); this implementation counts
vertices (`k = K + 1`). Exact files, hashes, and tested cardinalities appear in
`data/manifest.json` and `data/provenance.json`.

Across the saved benchmark cases, the mean cost/optimum ratio is **1.0052**, the
maximum is **1.1667**, and **87** costs equal the published optimum. The solver
receives only the graph and `k`; reference optima are used for evaluation after
the solver returns. Large-instance optima were supplied by the published
benchmark archive, not computed by this repository.

- `kmst/`: solver source.
- `tests/`: exhaustive small-graph and structural regression checks.
- `scripts/fetch_data.py`: checksum-verified benchmark retrieval.
- `scripts/run_benchmarks.py`: sequential benchmark runner.
- `scripts/verify_saved_results.py`: independent verification of all saved
  trees, using neither the solver nor NetworkX.
- `scripts/make_report.py`: figures, numerical summaries, CSV, and LaTeX tables.
- `scripts/stress_validation.py`: the 600-graph seeded stress experiment.
- `results/raw/`: complete selected vertex and edge sets, costs, timings, and
  solver source hashes for all 196 cases.
- `figures/`: vector PDF and PNG versions of the figures. Each colored curve
  represents one input graph; every curve evaluates this implementation.

## Implementation details

The source retains the full laminar component history. Event waiting times
carry their derivatives with respect to the primal-dual parameter, enabling
one-sided tie ordering. Tree selection uses attachment kernels and recursively
considers every maximal qualifying induced subproblem.

Event calculations use double-precision arithmetic with a base tolerance of
`2e-8`. The transition search tries tied set events and tight-edge exchanges,
including both component histories when simultaneous merges differ. It reports
failure if it cannot find a valid elementary transition. This numerical search
is not a complete exact-arithmetic implementation for all degenerate inputs.

The supplied validation records cover 134 tests, including 718 small
graph-cardinality comparisons with exhaustively computed optima, and a further
2,186 graph-cardinality stress cases. These checks and the benchmark results
support the implementation; they are not a formal proof about floating-point
execution or a tighter worst-case approximation guarantee.

The underlying primal-dual approach builds on Paul et al., *Budgeted
Prize-Collecting Traveling Salesman and Minimum Spanning Tree Problems*.
Their [related implementation](https://github.com/alicepaul/Prize-Collecting-TSP-with-Budget)
is a separate project. This Python solver was written from the k-MST manuscript.
