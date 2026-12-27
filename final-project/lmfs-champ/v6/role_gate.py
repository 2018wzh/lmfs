"""Build local-only supervised data from DOI 10.17632/fzrj2xc9rt.2 with guarded mask controls."""
from train_gate import D,V,read,Checks,pp,sha
import json,random,hashlib,tarfile,math,io
from PIL import Image
from collections import Counter
ROOT=D/'contrast_aot'
LETTERS='ABCDEFGHI'
ORDERS=('123456789','974812635')

def canonical(x):
    label=x.get('answer','').strip().strip('。. ')
    return int(ORDERS[x['shift']][LETTERS.index(label)])-1 if label in list(LETTERS) else -1

def make():
    reference=json.loads((ROOT/'metadata.json').read_text('utf8'))
    runs=read(ROOT/'rollouts.jsonl')
    table={(r['id'],r['tiles'],r['shift']):r for r in runs if not r.get('error')}
    out=D/'pools/c1'
    images=out/'images/role'
    images.mkdir(parents=True,exist_ok=True)
    rng=random.Random(626004)
    rows=[]; cnt=Counter()
    gate=Checks()
    for k,rec in enumerate(reference):
        rid=rec['id']; names=rec['candidates']; target=names.index(rec['name'])
        first=rec['first']
        avail=[v for v in range(1,10) if v!=first]
        tests=['',str(first),'123456789']+[str(first)+str(v) for v in avail]
        if not all((rid,t,s) in table for t in tests for s in (0,1)):
            cnt['incomplete']+=1;continue
        def votes(t):return [canonical(table[rid,t,s]) for s in (0,1)]
        cnt['n']+=1
        for state,t in [('blank',''),('one',str(first)),('full','123456789'),('center',str(first)+str(5 if first!=5 else 2))]:
            v=votes(t)
            cnt[state+'_correct']+=int(v[0]==target)
            cnt[state+'_stable']+=int(v[0]==v[1]==target)
        ready=[v for v in avail if votes(str(first)+str(v))==[target,target]]
        cnt['has_stable_pair']+=int(bool(ready))
        cnt['total_stable_pairs']+=len(ready)
        cnt['pairs_with_both_logits']+=sum(all(set(table[rid,str(first)+str(v),s]['lp'])==set(LETTERS) for s in (0,1)) for v in avail)
        cnt['pairs']+=8
        with Image.open(ROOT/(rid+'.png')) as im:
            image=im.convert('RGB')
        # A positive example requires two permutations to agree. Never give privileged full-view features as input.
        can_pick=votes('123456789')==[target,target] and target not in votes('') and target not in votes(str(first)) and len(ready)==1
        def write(tiles,label=None):
            basename=rid+'_'+''.join(map(str,tiles))+'_'+('pick' if label else 'cast')+'.png'
            path=images/basename
            pic=Image.new('RGB',image.size,'#142236')
            for t in tiles:
                r,c=divmod(t-1,3)
                xy=(c*128,r*128,c*128+128,r*128+128)
                pic.paste(image.crop(xy),xy)
            pic.save(path)
            if label:
                prompts=pp.build_pick_prompt('九宫格猜角色。候选名单：'+'、'.join(names),available=avail)
                answer=str(label);prefix='[PICK]'
            else:
                arr=names[:];rng.shuffle(arr)
                prompts=pp.build_cast_prompt('九宫格猜角色。根据已显示的图片猜角色名。已完成选格，直接回答。',arr)
                answer=LETTERS[arr.index(rec['name'])];prefix='[CAST]'
            meta=dict(origin_id=rid,group_id=rec['group_id'],franchise='AOT',source=rec['source'],
               source_image_hash=rec['source_sha256'],split='train',visible_tiles=tiles,image_sha256=sha(path))
            if label:meta['available_tiles']=avail
            row=dict(id=basename[:-4],kind='cast',prefix=prefix,prompt=prompts,target=answer,
                     image=path.relative_to(out).as_posix(),meta=meta)
            if gate.admit(row,out):rows.append(row)
            else:cnt['rejected']+=1
        if can_pick:write([first],ready[0])
        if votes('123456789')==[target,target]:write(list(range(1,10)))
        if ready and target not in votes(''):
            rng.shuffle(ready)
            for choice in ready[:2]:write([first,choice])
    assert cnt['n']>0
    result=dict(source=cnt,accepted=Counter(x['prefix'] for x in rows),names=len({x['meta']['group_id'] for x in rows}))
    print(result)
    (ROOT/'report.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
    (ROOT/'eligible.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),'utf8')
if __name__=='__main__':make()
