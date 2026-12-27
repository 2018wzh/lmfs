"""Fresh paired training assets. Synthetic diagrams and two independent answer calculations."""
from pathlib import Path
from hashlib import sha256
import sys,json,random,io,zipfile
from collections import Counter
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/'transfer_math'))
import generate as g
from history import ROOT,digest,pixel_hash
M=D/'grids'
kinds=['border','rows','path','surface']
def oracle(kind,a,large):
    h,w=len(a),len(a[0])
    if kind=='border':
        cells={(i,j) for i in range(h) for j in range(w) if a[i][j]}
        edges=set()
        for i,j in cells:
            pts=[(i,j),(i+1,j),(i+1,j+1),(i,j+1)]
            for x,y in zip(pts,pts[1:]+pts[:1]):
                edges.symmetric_difference_update({tuple(sorted((x,y)))})
        return len(edges)
    if kind=='rows':
        return sum(sorted(r)[-1 if large else 0] for r in a)
    if kind=='path':return g.brute_paths(a,large)[0]
    cubes={(i,j,k)for i,r in enumerate(a)for j,v in enumerate(r)for k in range(v)}
    return sum((i+x,j+y,k+z)not in cubes for i,j,k in cubes for x,y,z in ((0,0,1),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0)))
def lesson(kind,a,large):
    cells=json.dumps(a,separators=(',',':'))
    start='a='+cells+'\n'
    op='max' if large else 'min'
    desc='largest' if large else 'smallest'
    if kind=='border':
        return ('Each blue square has unit side length. What is the total perimeter of all blue regions? Count boundaries next to white cells and exterior space, including holes.',
                start+'s=0\nfor i,r in enumerate(a):\n for j,v in enumerate(r):\n  if v:s+=4-2*(r[j-1] if j else 0)-2*(a[i-1][j] if i else 0)\nresult=s')
    if kind=='rows':
        return (f'In every horizontal row pick its {desc} number once. What is the sum of the selected numbers?',start+f'result=sum({op}(r) for r in a)')
    if kind=='path':
        return (f'From the top left square to the bottom right, walk only right or down. What is the {desc} possible sum of visited entries, including the endpoints?',g.compact('route',(a,large)))
    return ('Each entry is the height of a vertical stack of unit cubes standing on a table. How many unit square faces are exposed to air? Exclude the bottom faces on the table.',
            start+'s=0\nfor i,r in enumerate(a):\n for j,v in enumerate(r):\n  s+=(v>0)+4*v-2*min(v,r[j-1] if j else 0)-2*min(v,a[i-1][j] if i else 0)\nresult=s')
def pack():
    history=json.loads((g.HERE/'history_hashes.json').read_bytes())
    for name,sha in history['manifests'].items():assert digest((ROOT/name).read_bytes())==sha
    assert not history['unfound_training_hashes']
    used=set(history['training_hashes']+history['base_hashes']+history['pixel_hashes'])
    for folder in (g.HERE,D.parent/'teaching_pair/qwen4/images'):
        for f in folder.glob('*.png'):used.update((digest(f.read_bytes()),pixel_hash(f.read_bytes())))
    gate=g.Checks();tok=g.tokenizer()
    seen=set();rng=random.Random(25261209)
    public=[];private=[];accepted=[];tokens=[]
    M.mkdir(exist_ok=True); (M/'images').mkdir(exist_ok=True)
    assert not (D/'grid_train.zip').exists()
    with g.sandbox.SandboxPool(1) as pool:
        for i in range(32):
            for kind in kinds:
                hi=i%2==0
                h,w=[(3,3),(3,4),(4,4),(4,5),(5,4),(5,5),(4,3),(3,5)][(i+3*(i//8))%8]
                for _ in range(500):
                    a=[[rng.randint(0,1 if kind=='border' else 8)for _ in range(w)]for _ in range(h)]
                    b=[r[:] for r in a]
                    p,q=rng.randrange(h),rng.randrange(w)
                    b[p][q]=(1-a[p][q])if kind=='border' else rng.randrange(10)
                    x,y=[oracle(kind,u,hi)for u in (a,b)]
                    if x!=y and min(x,y)>0 and not any(str(u)in seen for u in (a,b)):break
                else:raise ValueError(kind)
                for cells,correct in [(a,x),(b,y)]:
                    seen.add(str(cells))
                    prompt,code=lesson(kind,cells,hi)
                    prompt+=' Give only the number.'
                    length=len(tok.encode(code,add_special_tokens=False).ids)
                    assert length<160 and g.execute(pool,code)==correct,(kind,i,length)
                    tokens.append(length)
                    blob=g.draw_grid('percent' if kind=='border' else 'stack',i+9,cells)
                    sig,px=digest(blob),pixel_hash(blob)
                    assert px==g.vd.pixel_hash(blob) and not {sig,px}&(gate.im|used)
                    used.update((sig,px))
                    uid=sig[:24];name='images/'+uid+'.png'
                    (M/name).write_bytes(blob)
                    grp=f'z7_grid_{kind}_{i:02}'
                    meta=dict(split='train',source='v7_generated',group_id=grp,image_sha256=sig,family=kind,answer=correct)
                    rec=dict(id=uid,kind='math',prefix='[CALC]',prompt=g.pp.build_math_calc_prompt(prompt),image=name,target=code,meta=meta)
                    assert gate.admit(rec,M),(kind,i,'not admitted')
                    public.append(dict(id=uid,image=name,prompt=prompt))
                    private.append(dict(id=uid,cells=cells,large=hi,kind=kind,answer=correct,group=grp))
                    accepted.append(rec)
    assert len(public)==len(seen)==256
    for name,rows in [('admitted',accepted),('truth',private)]:
        (M/(name+'.jsonl')).write_bytes(b''.join(json.dumps(r,ensure_ascii=False).encode()+b'\n'for r in rows))
    data=json.dumps(public,ensure_ascii=False).encode()
    with zipfile.ZipFile(D/'grid_train.zip','x') as z:
        for n,b in [('inputs.json',data)]+[(r['image'],(M/r['image']).read_bytes())for r in public]:
            entry=zipfile.ZipInfo(n,(2026,12,25,0,0,0));entry.external_attr=0o100600<<16
            z.writestr(entry,b,compress_type=zipfile.ZIP_DEFLATED)
    manifest=dict(train=len(accepted),n_pairs=len(accepted)//2,checked=len(tokens),max_tokens=max(tokens),by_kind=Counter(x['kind']for x in private),sha=digest((D/'grid_train.zip').read_bytes()),input=digest(data),eligible=digest((M/'admitted.jsonl').read_bytes()),truth=digest((M/'truth.jsonl').read_bytes()))
    (M/'manifest.json').write_text(json.dumps(manifest,indent=2),'utf8')
    print(manifest)
if __name__=='__main__':pack()
