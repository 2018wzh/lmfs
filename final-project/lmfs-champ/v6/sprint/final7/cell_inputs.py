"""Make target-free visual queries at the changed cell and a matched unchanged cell."""
from pathlib import Path
from collections import defaultdict
import json,random,hashlib,zipfile
D=Path(__file__).resolve().parent
h=lambda b:hashlib.sha256(b).hexdigest()
def build():
    r=D/'grids/truth.jsonl';assert h(r.read_bytes())=='b625860ab74cc4e93c78ea75c51b6527d4d8b84d3d081e8eabdb29d697b264e8'
    ref={x['id']:x for x in map(json.loads,r.read_bytes().splitlines())}
    with zipfile.ZipFile(D/'h75/teacher_inputs.zip')as z:
        keys=[x['image'] for x in json.loads(z.read('rows.json'))]
    groups=defaultdict(list)
    for sig in keys:groups[ref[sig[:24]]['group']].append(sig)
    assert len(groups)==125
    rng=random.Random(86442);items=[];private={}
    for group,ids in groups.items():
        a,b=[ref[sig[:24]]['cells']for sig in ids]
        rows,cols=len(a),len(a[0])
        points=[(i,j)for i in range(rows)for j in range(cols)]
        [different]=[(i,j)for i,j in points if a[i][j]!=b[i][j]]
        other=rng.choice([(i,j)for i,j in points if (i,j)!=different and (i==different[0]or j==different[1])])
        for site,(i,j) in [('change',different),('control',other)]:
            for sig,m in zip(ids,(a,b)):
                uid=h((sig+str(i)+','+str(j)).encode())[:24]
                items.append(dict(id=uid,image=sig,row=i+1,col=j+1,h=rows,w=cols,binary=ref[sig[:24]]['kind']=='border'))
                private[uid]=dict(pair=group,site=site,correct=m[i][j],kind=ref[sig[:24]]['kind'])
    rng.shuffle(items)
    raw=json.dumps(items,separators=(',',':')).encode()
    assert len(items)==len(private)==500
    (D/'cell_inputs.json').write_bytes(raw)
    (D/'cell_truth.json').write_text(json.dumps(private))
    print(h(raw))
if __name__=='__main__':build()
