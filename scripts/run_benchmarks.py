"""Run the benchmark suite sequentially, retaining selected tree edges."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kmst.io import read_graph
from kmst.solver import solve, cost, validate_tree


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--category', choices=['regular', 'dense', 'sparse', 'grid'])
    parser.add_argument('--graph')
    parser.add_argument('--k', type=int)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--retry-failures', action='store_true')
    parser.add_argument('--results-dir', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    rows = json.loads((ROOT / 'data/manifest.json').read_text())
    rows = [r for r in rows if (not args.category or r['category'] == args.category)
            and (not args.graph or r['graph'] == args.graph)
            and (args.k is None or r['k'] == args.k)]
    if not rows:
        parser.error('No benchmark cases match the requested filters')
    output = args.results_dir.resolve()
    raw = output / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    code_hash = hashlib.sha256(b''.join(p.read_bytes() for p in sorted((ROOT / 'kmst').glob('*.py')))).hexdigest()
    selected = []
    for row in rows:
        path = raw / f'{row["graph"]}_k{row["k"]}.json'
        if path.exists():
            previous = json.loads(path.read_text())
            if previous['code_sha256'] != code_hash:
                raise RuntimeError('Existing results use different solver code; choose a fresh --results-dir')
            if previous['status'] == 'ok' or not args.retry_failures:
                continue
        selected.append(row)
    if args.limit is not None:
        selected = selected[:args.limit]
    if not selected:
        print('All requested cases already have saved results; use --results-dir for a fresh run.')
        return
    processor = platform.processor()
    memory = None
    if sys.platform == 'darwin':
        processor = subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip()
        memory = int(subprocess.check_output(['sysctl', '-n', 'hw.memsize'], text=True))
    elif hasattr(os, 'sysconf'):
        try:
            memory = os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES')
        except (ValueError, OSError):
            pass
    environment = dict(python=sys.version, platform=platform.platform(), machine=platform.machine(),
                       processor=processor, memory_bytes=memory, code_sha256=code_hash,
                       execution='sequential; perf_counter wall time including internal checks; no warmup')
    (output / 'environment.json').write_text(json.dumps(environment, indent=2) + '\n')
    failed = 0
    for index, row in enumerate(selected, 1):
        graph_path = ROOT / 'data/graphs' / row['filename']
        if hashlib.sha256(graph_path.read_bytes()).hexdigest() != row['graph_sha256']:
            raise ValueError(f'Graph checksum mismatch: {graph_path.name}')
        graph = read_graph(graph_path)
        result = dict(row, code_sha256=code_hash, started_at=datetime.now().astimezone().isoformat())
        stats = {}
        start = time.perf_counter()
        try:
            tree = solve(graph, row['k'], stats, audit=True)
            elapsed = time.perf_counter() - start
            validate_tree(graph, tree, row['k'])
            value = cost(tree)
            assert row['optimum'] <= value <= 2 * row['optimum']
            result.update(status='ok', cost=value, ratio=value / row['optimum'], seconds=elapsed,
                          stats=stats, vertices=sorted(tree),
                          edges=sorted([min(u, v), max(u, v), d['weight']] for u, v, d in tree.edges(data=True)))
        except Exception:
            failed += 1
            result.update(status='error', seconds=time.perf_counter() - start, stats=stats,
                          error=traceback.format_exc())
        path = raw / f'{row["graph"]}_k{row["k"]}.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(path)
        print(f'{index}/{len(selected)} {row["graph"]} k={row["k"]}: {result["status"]} '
              f'cost={result.get("cost")} {result["seconds"]:.2f}s', flush=True)
    if failed:
        raise SystemExit(f'{failed} benchmark cases failed; inspect the saved error records.')


if __name__ == '__main__':
    main()
