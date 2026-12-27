"""Admission shared by the V5 expansion batches; no data read from the sealed servers."""
from pathlib import Path
import sys, hashlib, json, random, re
from collections import Counter
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from contracts import prompt_protocol as pp
from train.build_v4_dataset import vd, hit, exclusions, PINNED, v3
from contracts.build_split_manifest import source_paths
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
def load(path):
    return [json.loads(l) for l in path.read_text('utf8').splitlines() if l]
def dump(p, rows):
    p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf8',newline='\n')
def split(group):
    n=int(digest(group)[:12],16)%10
    return 'dev' if n==0 else 'check' if n==1 else 'train'
def row(kind,group,prompt,target,image='',**meta):
    return dict(id='v5_'+kind+'_'+digest(group+prompt+image+target)[:20],kind=kind,prefix=prompt.split('\n')[0],prompt=prompt,target=target,image=image,meta=dict(group_id=group,**meta))
class Gate:
    def __init__(self,out):
        self.out=out
        out.mkdir(parents=True,exist_ok=True)
        idx=ROOT/'datasets/v4_raw/bank52_exclusion_hashes.json'
        assert v3.file_sha256(idx)==PINNED['v4_raw/bank52_exclusion_hashes.json']
        self.ex=exclusions(json.loads(idx.read_text('utf8')))
        self.ph,self.ih,self.ng=vd.load_eval_fingerprints()
        self.banks=v3.load_bank_fingerprints(source_paths()[0])
        assert all((self.ph,self.ih,self.ng,self.banks['code_sigs'],self.banks['arc_grids']))
        self.ids=set()
        self.pt=set()
        self.dropped=Counter()
        self.rows=[]
        self.seen_image={}
        self.hist_images=set()
        for f in ['train','dev','check']:
            for r in load(HERE/(f+'.jsonl')):
                if r.get('image'):self.hist_images.add(r['meta']['image_sha256'])
    def add(self,r,part=None):
        group=r['meta']['group_id']
        kind=r['kind']
        dest=part or split(group)
        assert dest in ('train','dev','check')
        reason=None
        if hit(r,self.ex):reason='exclusion'
        elif kind=='code' and v3.extract_code_signatures(r['prompt'])&self.banks['code_sigs']:reason='signature'
        elif kind=='arc' and r['prefix']=='[GRID]' and r['target'].replace('\n','') in self.ex['arc_grids']:reason='grid'
        if r['image']:
            f=(self.out/r['image']).resolve()
            assert f.is_relative_to(self.out.resolve()) and f.is_file()
            sha=v3.file_sha256(f)
            r['meta']['image_sha256']=sha
            pix=vd.pixel_hash(f.read_bytes())
            if sha in self.hist_images or self.seen_image.get(pix,(group,dest))!=(group,dest):reason='image_overlap'
            self.seen_image[pix]=(group,dest)
        if not reason:
            errs=vd.validate_record(r,1,self.out,self.ph,self.ng,self.ids,self.pt,eval_image_hashes=self.ih)
            if errs:reason='frozen_match' if any('LEAKAGE' in s for s in errs) else 'duplicate_or_schema'
        if reason:
            self.dropped[kind+'/'+reason]+=1
            return False
        r['meta']['split']=dest
        self.rows.append(r)
        return True
    def save(self):
        groups={}
        report={'rejected':self.dropped,'accepted_checks_hits':0,'source_index_sizes':[len(self.ph),len(self.ih),len(self.ng)]}
        for part in ['train','dev','check']:
            rs=[r for r in self.rows if r['meta']['split']==part]
            for r in rs:
                assert groups.setdefault(r['meta']['group_id'],part)==part
                assert not hit(r,self.ex)
            dest=self.out/(part+'.jsonl')
            dump(dest,rs)
            report[part]=dict(n=len(rs),kinds=Counter(r['kind'] for r in rs),groups=len(set(r['meta']['group_id'] for r in rs)),sha256=v3.file_sha256(dest))
        (self.out/'manifest.json').write_text(json.dumps(report,indent=2),'utf8')
        print(report,flush=True)
