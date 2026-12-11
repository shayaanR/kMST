"""Independent verifier: uses neither the solver nor NetworkX."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'data/manifest.json').read_text())
verified=[]
for row in manifest:
    path=ROOT/'results/raw'/f'{row["graph"]}_k{row["k"]}.json'
    result=json.loads(path.read_text())
    assert result['status']=='ok',path
    graph_path=ROOT/'data/graphs'/row['filename']
    assert hashlib.sha256(graph_path.read_bytes()).hexdigest()==row['graph_sha256']
    text=graph_path.read_text().splitlines()
    assert int(text[0])==row['n'] and int(text[1])==row['m']
    original={}
    for line in text[2:]:
        if line.strip():
            u,v,w=map(int,line.split())
            original[tuple(sorted((u-1,v-1)))]=w
    chosen=result['vertices'];edges=result['edges']
    assert len(chosen)==len(set(chosen))==row['k']
    assert all(0<=v<row['n'] for v in chosen)
    assert len(edges)==row['k']-1
    parent={v:v for v in chosen}
    def find(v):
        while parent[v]!=v:
            parent[v]=parent[parent[v]];v=parent[v]
        return v
    total=0
    for u,v,w in edges:
        assert u in parent and v in parent
        assert original[tuple(sorted((u,v)))]==w
        a,b=find(u),find(v)
        assert a!=b,'Cycle in selected edges'
        parent[a]=b;total+=w
    assert len({find(v) for v in chosen})==1
    assert total==result['cost']
    official=ROOT/row['optimum_source']
    assert hashlib.sha256(official.read_bytes()).hexdigest()==row['optimum_source_sha256']
    ref={int(parts[1])+1:int(parts[2]) for line in official.read_text().splitlines()[1:]
         if len(parts:=line.split())>=3}
    assert row['optimum']==result['optimum']==ref[row['k']]
    assert row['optimum']<=total<=2*row['optimum']
    assert abs(result['ratio']-total/row['optimum'])<1e-12
    verified.append(dict(graph=row['graph'],k=row['k'],cost=total,optimum=row['optimum']))
summary={'verified_cases':len(verified),'graph_count':len({r['graph'] for r in verified}),
         'checks':['input hashes','vertex cardinality','edge membership and integer costs',
                   'acyclicity via union-find','connectivity','total integer cost',
                   'independent authors optimum archive','ratio arithmetic','observed cost <= 2 OPT']}
assert len(verified)==196
(ROOT/'results/independent_verification.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2))
