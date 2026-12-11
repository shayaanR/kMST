"""Download the documented benchmark inputs and verify every SHA-256 hash."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import shutil
import ssl
import subprocess
import tarfile
from urllib.error import URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
import certifi

ROOT = Path(__file__).resolve().parents[1]


def download(url):
    request = Request(url, headers={'User-Agent': 'kMST-research-reproduction'})
    try:
        with urlopen(request, timeout=90, context=ssl.create_default_context(cafile=certifi.where())) as response:
            return response.read()
    except URLError as error:
        if not isinstance(error.reason, ssl.SSLCertVerificationError) or not shutil.which('curl'):
            raise
        # System curl can validate chains using the OS trust store. Certificate
        # verification remains enabled; downloaded bytes are also hash-checked.
        return subprocess.check_output(['curl', '--fail', '--location', '--silent',
                                        '--show-error', '--max-time', '90', url])


def checked_write(path, content, expected):
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f'Checksum mismatch: {path.name}')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_bytes(content)
    temporary.replace(path)


def main():
    manifest = json.loads((ROOT / 'data/manifest.json').read_text())
    source = json.loads((ROOT / 'data/provenance.json').read_text())
    graphs = {r['filename']: r for r in manifest}

    def fetch_graph(item):
        name, row = item
        path = ROOT / 'data/graphs' / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == row['graph_sha256']:
            return
        content = download(source['graph_url_base'] + quote(name))
        checked_write(path, content, row['graph_sha256'])

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch_graph, graphs.items()))
    optima = {r['optimum_source']: r['optimum_source_sha256'] for r in manifest}
    missing = [(p, h) for p, h in optima.items()
               if not (ROOT / p).exists() or hashlib.sha256((ROOT / p).read_bytes()).hexdigest() != h]
    if missing:
        archive_bytes = download(source['optima_archive_url'])
        if hashlib.sha256(archive_bytes).hexdigest() != source['optima_archive_sha256']:
            raise ValueError('Optimal-value archive checksum mismatch')
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode='r:gz') as archive:
            for target, expected in missing:
                matches = [m for m in archive.getmembers()
                           if m.isfile() and Path(m.name).name == Path(target).name]
                if len(matches) != 1:
                    raise ValueError(f'Ambiguous or missing archive member: {target}')
                with archive.extractfile(matches[0]) as handle:
                    checked_write(ROOT / target, handle.read(), expected)
    print(f'Verified {len(graphs)} graph files and {len(optima)} optimal-value files.')


if __name__ == '__main__':
    main()
