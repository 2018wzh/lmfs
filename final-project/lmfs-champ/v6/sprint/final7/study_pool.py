"""Two aligned training treatments. Same MB replay, image order and facts, CE on fresh targets only."""
from pathlib import Path
import sys,collections,json,hashlib,random,zipfile
D=Path(__file__).resolve().parent
V6=D.parents[1]
C=D.parent/'teaching_pair/qwen4'
sys.path[:0]=[str(V6),str(D.parent)]
from train_gate import Checks
from decode_grid import parse
from grade_teacher import digest,load
from short_math.build import tokenizer
def sha(b):return hashlib.sha256(b).hexdigest()
def read_prompt(binary):
    encoding='Use 1 for blue and 0 for white.' if binary else 'Each printed number is one cell. Ignore shading.'
    return '[CHECK]\nTranscribe the entire grid as a nested JSON array of integers, one array per row from top to bottom, cells left to right. '+encoding+' Output only the array.'
def gate():
    g=Checks()
    ix=json.loads((V6.parent/'contracts/leakage_index.json').read_bytes())
    assert ix['object_index']
    g.e[1].extend((i,k,set(ng))for i,k,ng in ix['object_index'])
    return g
def make():
    assert __debug__
    p=D/'grids'
    m=json.loads((p/'manifest.json').read_bytes())
    assert digest(p/'admitted.jsonl')==m['eligible']=='fbebb7719d52b25927b0d778ddbcf71714e3e28bb526adbb3f44aacb913f048e'
    assert digest(p/'truth.jsonl')==m['truth']=='b625860ab74cc4e93c78ea75c51b6527d4d8b84d3d081e8eabdb29d697b264e8'
    assert digest(D/'grid_out.jsonl')=='264c0450264b6b8c1c11e09305e253595b7e17057485532176813c52f106634a'
    assert digest(C/'train.jsonl')=='54de7be6938eca26dee3d1a4b18b9c19ad5ce8d098087ce604eaa2d2fb9b34e7'
    for name,h in json.loads((C/'manifest.json').read_bytes())['gate_sha256'].items():
        assert digest(V6.parent/name)==h
    approved={t['id']:t for t in load(p/'admitted.jsonl')}
    gold={t['id']:t for t in load(p/'truth.jsonl')}
    seen={};groups=collections.defaultdict(list)
    for t in load(D/'grid_out.jsonl'):
        if t['arm']!='facts' or t.get('finish')!='stop':continue
        uid=t['id']
        assert t['sha']==approved[uid]['meta']['image_sha256']
        try:fmt,x=parse(t['answer'])
        except (ValueError,TypeError):continue
        if x!=gold[uid]['cells']or any(type(v)is not int for row in x for v in row):continue
        seen[uid]=x;groups[gold[uid]['group']].append(uid)
    chosen={k for pair in groups.values() if len(pair)==2 for k in pair}
    assert len(chosen)==250 and len(seen)==253
    ctrl=collections.defaultdict(list)
    for row in load(C/'train.jsonl'):
        assert row['meta']['split']=='train'
        ctrl[row['kind']].append(row)
    amount=dict(math=80,code=30,arc=30,picture=30,cast=30,poem=30,riddle=20,object=12)
    rng=random.Random(75311)
    replay=[row for k,n in amount.items() for row in rng.sample(ctrl[k],n)]
    assert len(replay)==262
    order=replay+[t for key,t in approved.items() if key in chosen]
    rng.shuffle(order)
    tok=tokenizer()
    files={};stats={};sequences=[]
    for arm in ('script','reader'):
        g=gate()
        rows=[];imgs={};cnt=[];seq=[]
        for x in order:
            row=dict(x)
            uid=row['id']
            new=uid in chosen
            if new and arm=='reader':
                row.update(prompt=read_prompt(gold[uid]['kind']=='border'),prefix='[CHECK]',target=json.dumps(seen[uid],separators=(',',':')))
            if new:
                assert not row['meta'].get('diagnostic_only')
                row['meta']=dict(row['meta'],teacher_checked=True,source='v7_generated')
                cnt.append(len(tok.encode(row['target'],add_special_tokens=False).ids))
            root=p if new else C
            assert row['meta']['split']=='train' and g.admit(row,root),(uid,'rejected')
            if row.get('image'):
                im=root/row['image'];sig=digest(im)
                assert sig==row['meta']['image_sha256']
                imgs[row['image']]=sig
            seq.append((uid,row.get('image')))
            rows.append(row)
        assert len(g.ids)==len(g.pt)==len(rows)==512 and max(cnt)<160
        b=b''.join(json.dumps(r,ensure_ascii=False,separators=(',',':')).encode()+b'\n'for r in rows)
        state=hashlib.sha256(b'train.jsonl\0'+hashlib.sha256(b).digest())
        for k,h in sorted(imgs.items()):state.update(k.encode()+b'\0'+bytes.fromhex(h))
        files[arm+'.jsonl']=b
        stats[arm]=dict(rows=len(rows),images=len(imgs),new_targets=len(cnt),max=max(cnt),mean=sum(cnt)/len(cnt),
                train=sha(b),dataset=state.hexdigest())
        sequences.append(seq)
    assert sequences[0]==sequences[1]
    meta=dict(arms=stats,replay=amount,images=m['sha'],teacher=digest(D/'grid_out.jsonl'),families=collections.Counter(gold[k]['kind']for k in chosen),
        pairs=len(chosen)//2,object_index=True,original_order=sha(json.dumps(sequences[0]).encode()),hidden_reused=False)
    files['pool.json']=json.dumps(meta,indent=2).encode()
    with zipfile.ZipFile(D/'lessons.zip','x')as z:
        for name,b in files.items():
            e=zipfile.ZipInfo(name,(2026,12,25,0,0,0));e.external_attr=0o100600<<16
            z.writestr(e,b,compress_type=zipfile.ZIP_DEFLATED)
    meta['bundle']=digest(D/'lessons.zip')
    (D/'lessons.json').write_text(json.dumps(meta,indent=2))
    print(meta)
if __name__=='__main__':make()
