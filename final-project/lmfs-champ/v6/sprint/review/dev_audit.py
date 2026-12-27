"""Offline audit of already completed local Dev runs. Never export text or labels."""
import os,sys,re,json,gzip,math,ast,hashlib
from collections import Counter
from pathlib import Path
runs=['mb_tuning2','mb_tuning','shared_retest','mb_shared_4']
kinds='arc picture riddle math code poem cast object'.split()
def sha(b):return hashlib.sha256(b).hexdigest()
def safe(s):
    if s is None:return ''
    if not isinstance(s,str) or not re.fullmatch('[A-Za-z_0-9:.+-]{1,90}',s):return 'other'
    return s
def val(q):
    if isinstance(q,float):return round(q,5) if math.isfinite(q) else None
    if isinstance(q,(bool,int)) or q is None:return q
    return safe(q)
def get(x,keys):return {k:val(x[k]) for k in keys.split() if k in x}
def shape(raw):
    src=re.sub(r'^\x60{3}(?:python|py)?\s*','',raw.strip()).removesuffix(chr(96)*3).rstrip()
    if not src or len(src)>12000:return 'empty'
    try:f=list(ast.walk(ast.parse(src)))
    except Exception:return 'parse_failed'
    x=[]
    if any(isinstance(n,ast.List) and any(isinstance(k,ast.List) for k in n.elts) for n in f):x.append('matrix')
    for l,k in [('loop',(ast.For,ast.While,ast.comprehension)),('branch',(ast.If,ast.IfExp)),('arith',ast.BinOp)]:
        if any(isinstance(n,k)for n in f):x.append(l)
    return '+'.join(x) or 'other'
def parse(q):
    k=q['kind'];assert k in kinds and re.fullmatch(r'bank-\d\d-\d\d',q['id'])
    d=q['diagnostics'];v=d.get('verify') or {};m=v.get('meta') or {}
    z=dict(first=safe(d.get('first_source')),source=safe(d.get('final_source')),proposal=bool(v),selected=v.get('selected'),proposed=safe(v.get('source')),changed=q['fast']!=q['final'])
    z.update(get(m,'verify_decision'))
    if k=='object':
        z.update(first='single_list',source='single_list',top5=q['object_top5_correct'],options=len(d['top_candidates']))
    if k=='math':
        z.update(get(m,'mode numeric_evidence_count conflict facts_verified pre_vote_decision pre_vote_confidence proposal_overruled retryable'))
        z['clusters']=[dict(asts=int(c['distinct_asts']),fast=c['has_fast'],members=[safe(i) for i in c['sources']]) for c in m.get('clusters',[])]
        z['ast_shape']=[shape(x['text']) for x in q['requests'] if x.get('stage')=='calc']
    if k=='arc':
        z.update(get(m,'tier candidates_checked valid_votes stage_completed'))
        if m.get('rule'):
            r=m['rule'];z['rule_family']=safe(r.split('(')[0].strip('_'))
            names=re.findall(r"'([a-z_]+)'",r)
            if names:z['rule_family']+='.'+safe(names[0])
        if 'ops_attempted'in m:z['views']=len(m['ops_attempted'])
        if 'vote_counts' in m:z['votes']=sorted((int(a) for a in m['vote_counts'].values()),reverse=True)
    if k=='code':
        z.update(get(m,'codet candidates_count valid_candidates replaced_c0 repaired pass_at_k_proxy replace_reason policy retryable'))
        z['test_count']=get(m.get('tests_used',{}),'gold silver bronze')
        z['checks']=get(m.get('diagnostics',{}),'public_passed elapsed_s duplicate_asts protected_source')
        z['cluster_sizes']=[int(c['size']) for c in m.get('clusters',[])]
        z['ast_error']=bool(d.get('fast_ast_error'));z['first_shape']=shape(q['fast']);z['last_shape']=shape(q['final'])
    if k=='cast':
        a=d['cast_multi']
        z.update(get(a,'valid_orders missing_orders disagreement agreement_3way margin jsd top2_stable verify_decision'))
        z['alt']=get(a.get('cast_alt',{}),'decision valid_orders base_confidence base_margin')
        z['tile_count']=len(d['visible_tiles']);assert z['tile_count']==2
        z['top_votes']=sorted(Counter(a.get('per_shift_top1',[])).values(),reverse=True)
        z['norders']=len(a.get('per_shift_probs',[]));z['nextra']=len(a.get('alt_shift_probs',[]))
        p=a.get('label_scores',{})
        if isinstance(p,dict):z['confidence']=round(max(p.values()),5) if p else None
    if k=='picture':
        z['swaps']=[val(x['margin']) for x in m.get('attempts',[]) if 'margin' in x]
        z.update(get(m,'replaced_c0'))
    if k=='riddle':
        z.update(get(m,'conflict margin'))
        z['options']=len(m.get('origins',{})) if v else None
    if k=='poem':
        z['gaps']=int(d['missing_chars']);o=m.get('origins',{})
        z['options']=len(o) if v else None
        z['origins']=dict(Counter(safe(t)for vs in o.values()for t in vs))
        z['selected_origins']=[safe(a) for a in o.get(m.get('missing_chars'),[]) if v.get('selected')]
        if v.get('selected'):assert z['selected_origins']
        z['attempts']=[get(a,'anchor_queries title_queries distinct_names title_lane alternate aligned matches') for a in m.get('attempts',[]) if isinstance(a,dict)]
    req=q['requests'];called=[a for a in req if 'token_ids'in a]
    assert all(q[g] in ('correct','wrong','review') for g in ('fast_grade','final_grade'))
    z.update(fast=q['fast_grade'],final=q['final_grade'],first_ms=round(q['fast_ms']),ms=round(q['final_ms']),
        stages=dict(Counter(safe(t['stage']) for t in req)),n=len(req),gen=len(called),
        tokens=sum(len(t['token_ids']) for t in called),cut=sum(t.get('finish_reason')=='length' for t in called),
        explicit=sum('<think>' in t.get('text','') or '</think>' in t.get('text','') for t in called),
        lengths=[len(t['token_ids']) for t in called],limits=[t['max_tokens'] for t in called],
        flags=[safe(t) for t in q['error_tags']])
    return z
def main():
    assert __debug__ and Path.cwd().name=='sprint7'
    evidence={};qs={};history={}
    for tag in runs:
        d=Path(tag);s=json.loads((d/'report.json').read_text())
        assert (d/'exit').read_text().startswith('done 0 ') and s['summary']['total']==448 and s['summary']['independent_total']==392
        assert s['summary']['snapshot']=='local_bank_sha256' and s['summary']['calib_requests']==s['summary']['locked_holdout_requests']==0
        assert s['recipe']['model']=='mb' and s['recipe']['version']=='fix04' and s['recipe']['seed'] in (6101,6102)
        raw=(d/'dev28/dev_v41_details.jsonl').read_bytes()
        rows=sorted(map(json.loads,raw.splitlines()),key=lambda x:x['id'])
        assert len(rows)==len({x['id']for x in rows})==448
        assert sha('\n'.join(x['id']+x['kind']for x in rows if x['kind']!='object').encode())==s['id_fingerprint']=='ceaa4cc85bc2d60a3ec656d849a4abb4ba5e0d01bb53d8504c2e6615e95b6926'
        assert Counter(x['kind']for x in rows)=={k:56 for k in kinds}
        assert all(Counter(x['kind']for x in rows if x['id'].startswith(b+'-'))=={k:2 for k in kinds}for b in {x['id'][:-3]for x in rows})
        evidence[tag]={'detail_sha256':sha(raw),'score':s['summary']['final_points'],'seed':s['recipe']['seed'],'observations':448}
        for q in rows:
            item=qs.setdefault(q['id'],{'kind':q['kind'],'runs':{}})
            assert item['kind']==q['kind']
            item['runs'][tag]=parse(q)
            history.setdefault(q['id'],[]).append((q['fast'],q['final']))
    assert len(qs)==448
    for key,x in qs.items():
        v=history[key]
        for tag,(f,g) in zip(runs,v):
            x['runs'][tag]['eq_first']=next(i for i,r in enumerate(v) if r[0]==f)
            x['runs'][tag]['eq_final']=next(i for i,r in enumerate(v) if r[1]==g)
    blob=json.dumps(dict(runs=runs,evidence=evidence,questions=qs),ensure_ascii=True,separators=(',',':')).encode()
    assert b'\\u' not in blob
    with gzip.open(sys.argv[1],'xb') as f:f.write(blob)
    print(len(qs),len(blob),Path(sys.argv[1]).stat().st_size,sha(blob))
if __name__=='__main__':main()
