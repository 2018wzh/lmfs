"""Independent numeric and execution checks for short English scripts and teacher rewrites."""
from pathlib import Path
import math, re, json, ast, sys, hashlib
from collections import Counter
from tokenizers import Tokenizer
D=Path(__file__).resolve().parent
V=D.parent/'v5'
sys.path.insert(0,str(D.parent))
from contracts import prompt_protocol as pp
from harness.sandbox import SandboxPool,check_ast_compliance
from train.build_v4_dataset import vd,hit,exclusions,PINNED

def read(p): return list(map(json.loads,p.read_text('utf8').splitlines()))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

class Checks:
    def __init__(self):
        f=D.parent/'datasets/v4_raw/bank52_exclusion_hashes.json'
        assert sha(f)==PINNED['v4_raw/bank52_exclusion_hashes.json']
        self.ex=exclusions(json.loads(f.read_text('utf8')))
        ix=json.loads((D.parent/'contracts/leakage_index.json').read_text('utf8'))
        assert set(ix['sources'])=={'local','remote'} and ix['manifest_sha256']==sha(D.parent/'contracts/split_manifest.json')
        self.e=(set(ix['prompt_hashes']),[(i,k,set(a)) for i,k,a in ix['ngram_index']])
        self.im=set(ix['image_hashes'])
        self.ids=set(); self.pt=set()
    def admit(self,r,root):
        if hit(r,self.ex):return False
        return not vd.validate_record(r,1,root,*self.e,self.ids,self.pt,eval_image_hashes=self.im)

def same(x,y):
    try:return math.isclose(float(x),float(y),rel_tol=1e-7,abs_tol=1e-7)
    except (TypeError,ValueError):return False

def check_code(sb,s,tokenizer,label):
    if not s or check_ast_compliance(s) or len(tokenizer.encode(s,add_special_tokens=False).ids)>159:return 'code'
    nodes=list(ast.walk(ast.parse(s)))
    if any(isinstance(t,(ast.While,ast.Try,ast.ClassDef,ast.With)) or isinstance(t,ast.Name) and t.id.startswith('_') for t in nodes):return 'unsafe'
    if not any(isinstance(t,(ast.BinOp,ast.Call,ast.Compare,ast.comprehension)) for t in nodes):return 'constant'
    z=sb.eval_math_calc(s,1.5)
    if z['status']!='done' or not same(z.get('result'),label):return 'wrong'
    return None

def math_run():
    tok=Tokenizer.from_file(str(V/'evidence/candidate_v5_B4E2/model/tokenizer.json'))
    geom=V/'geometry/train.jsonl'
    assert sha(geom)==json.loads((geom.parent/'manifest.json').read_text('utf8'))['train']['sha256']
    assert sha(V/'train.jsonl')=='d9a50c07d2a98051390d71855d9466683595e3f65f5531bcea505ee976a95301'
    g={r['id']:r for r in read(geom) if r['prefix']=='[CALC]'}
    orig={r['id']:r for r in read(V/'train.jsonl') if r['prefix']=='[MATH]'}
    en={r['id']:r['en'] for r in read(V/'teacher.jsonl') if r.get('en')}
    eligible=[]; summaries={}
    guards=Checks()
    digits=lambda s:sorted(re.findall(r'\d+(?:\.\d+)?',s))
    with SandboxPool(1) as sb:
        for key,sample in [('b',orig),('cf',g),('a',g)]:
            d={r['id']:r for r in read(D/('math_cf.jsonl' if key=='cf' else 'calc_'+key+'.jsonl'))}
            assert d.keys()==sample.keys()
            c=Counter()
            for rid,x in d.items():
                item=sample[rid]; meta=item['meta']; pic=item['image']
                assert x['image_sha256']==meta['image_sha256']
                if meta.get('split','train')!='train':raise ValueError('wrong split')
                root=V if key=='b' else geom.parent
                if not (root/pic).is_file():
                    root=D.parent/'datasets/v4_raw'
                if not (root/pic).is_file():c['image_absent']+=1;continue
                assert sha(root/pic)==meta['image_sha256']
                gold=item['target'] if key=='b' else meta['answer']
                old=item['prompt'].split('\n')[1].strip()
                prompt=x.get('rewrite','').strip() if key=='cf' else en.get(rid,'').strip() if key=='b' else old
                if not prompt or digits(prompt)!=digits(old) or re.search(r'[\u4e00-\u9fff]|<\||\x60|the answer is|solution:|\n',prompt,re.I) or len(prompt.split())<4:
                    c['bad_translation']+=1;continue
                if key=='cf' and (not same(x.get('answer'),gold) or prompt==old):
                    c['bad_direct']+=1;continue
                if key!='cf' and x.get('finish')!='stop':c['truncated']+=1;continue
                code=pp.strip_markdown_fences(x.get('calc' if key=='cf' else 'text') or '').strip()
                issue=check_code(sb,code,tok,gold)
                if issue:c[issue]+=1;continue
                batch=[(pp.build_math_calc_prompt(prompt),code)]
                if key=='cf':batch.append(('[MATH]\n'+prompt,str(gold)))
                items=[]
                for j,(p,t) in enumerate(batch):
                    rec=dict(item,id=f'v6_{key}_{rid}_{j}',prefix=p.split('\n')[0],prompt=p,target=t,
                             meta=dict(meta,split='train',origin_id=rid,teacher_batch=key,
                                       group_id=meta.get('group_id') or 'v6base:'+meta['image_sha256']))
                    if guards.admit(rec,root):items.append(rec)
                if len(items)!=len(batch):c['frozen_or_duplicate']+=1;continue
                c['accepted_groups']+=1;eligible+=items
            assert sum(c.values())==len(sample)
            summaries[key]=dict(c)
    (D/'math_verified.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in eligible),'utf8')
    summaries['eligible_rows']=len(eligible)
    summaries['unique_images']=len(set(r['meta']['image_sha256'] for r in eligible))
    (D/'math_report.json').write_text(json.dumps(summaries,indent=2)+'\n','utf8')
    print(summaries)
if __name__=='__main__':math_run()
