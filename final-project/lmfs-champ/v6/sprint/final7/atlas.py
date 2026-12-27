"""Join observed events to a question-local slot index. Export no input, raw reply, label, logit or answer."""
from pathlib import Path
from collections import Counter
import sys,os,re,hashlib,statistics,json,gzip
from rank import collect,ident,Z,D,hit
from ledger import sanitize,extract
def allowed(x):
    if isinstance(x,str):return bool(re.fullmatch(r'[-a-zA-Z0-9_+. :,()/=]{0,114}',x))
    if x is None or type(x)in (bool,float,int):return True
    if type(x)in (list,tuple):return all(allowed(v)for v in x)
    if isinstance(x,dict):
        return all(k not in ('answer','value','text','response','code_text','prompt','gold','reference','solution','image','candidate','source_text','target','expected','choices','values','program')
            and allowed(k)and allowed(v)for k,v in x.items())
    return False
def event_summary(row,all_events):
    evidence=[]
    for evt in all_events:
        name=evt['event'];x=evt['fields']
        if name in ('native_route','native_decision','native_action','native_resume','native_segment','native_failure'):
            fields=extract(x,'kind_name','requested','reason','view','policy','limit','seconds','status','state','action','region','first_tokens','thought_tokens','answer_tokens','milliseconds','forwarded','after_view','images','image_count','prefix_preserved','continued','template_open','decision','exception')
            if x.get('view_box'):fields['view_box']=x['view_box']
            if x.get('support'):fields['support']=x['support']
            if name=='native_segment'and x.get('state')!='closed':
                fields.pop('thought_tokens',None)
                fields.pop('answer_tokens',None)
        elif name in ('quantity_check','extra_math','tie_review'):
            fields=extract(x,'rule','task','status','strategy','usable','decision','accepted','changed','original','cluster','ms','elapsed_ms','rows','cols','same','remaining_ms')
            if x.get('slots')is not None:fields['slots']=x['slots']
        elif name=='arc_rules':
            rule=x.get('rule')
            fields={'rule_family':str(rule).split('(')[0].strip()[:33] if rule else None,'certified':bool(rule)}
        elif name=='arc_public_check':
            fields=extract(x,'changed','valid_votes','winner_votes','new_votes')
        elif name=='short_review':
            fields=extract(x,'task','complete','distinct','max_votes','explicit_limit','changed_proposal','confirms_first')
        elif name=='visual_view':
            fields=extract(x,'task','trigger','status','ms','layout')
        elif name=='flex_budget'and x.get('task')!='math':
            fields=extract(x,'task','mode','reason','ms','left_ms')
            if type(x.get('limits'))is list:fields['limits']=x['limits']
        elif name in ('math_selection','math_facts','exact_number','math_vote','poem_recall'):
            fields=extract(x,'task','mode','decision','initial_decision','rule','conflict','winner_if_recorded','proposal_overruled','outcome','count','missing_count','calls','elapsed_ms')
        else:continue
        fields={k:v for k,v in fields.items() if allowed(v)}
        evidence.append(dict(event=name,observed_ms=evt['ms'],**fields))
    return evidence
def item(x):
    data,_=sanitize(x)
    ev=x['diagnostics'].get('z7',{}).get('events',[])
    data['events']=event_summary(x,ev)
    data.pop('event_types')
    data['ms_count']=len(ev)
    data['calls_total']=len(x['requests'])
    data['tokens_total']=sum(len(r.get('token_ids',[])) for r in x['requests'])
    data['cut_total']=sum(r.get('finish_reason')=='length'for r in x['requests'])
    links={t['fields']['request']:t['fields']for t in ev if t['event']=='calc_link'}
    ds={t['fields']['request']:t for t in ev if t['event']=='dispatch'}
    rs={t['fields']['request']:t for t in ev if t['event']=='response'}
    proof={t['fields']['source']:t['fields'] for t in ev if t['event']=='math_branch'}
    nseg=[t['fields']for t in ev if t['event']=='native_segment']
    by_slot={c['slot']:c for c in data['calls'] if c.get('slot')is not None}
    for rid,v in links.items():
        slot=v['slot']
        box=by_slot.get(slot)
        if box is not None and slot>=4:
            n=proof.get(f'CALC{slot}',{})
            box['supports_cluster']=n.get('cluster')
    by_order={t['fields']['order']:rid for rid,t in ds.items()}
    for c in data['calls']:
        if not c.get('sent'):continue
        rid=by_order.get(c['order'])
        if rid is None:continue
        c['start']=round(ds[rid]['ms'],2)
        if ds[rid]['fields'].get('native'):
            count=ds[rid]['fields'].get('images',0)
            c['native']=True
            c['images']=count
            c['stage']='native'
            if count==2:c['view']='both'
            for seg in nseg:
                if rid==seg.get('preview')and seg.get('action'):
                    c['stage']='native_choice'
                    c['action']=seg['action']
                if rid==seg.get('continuation')or (not seg.get('action') and rid==seg.get('preview')):
                    c['stage']='native_continuation'if seg.get('action')else'native'
                    c['native_status']=seg.get('state')
                    if seg['state']=='closed':
                        c['thought_tokens']=seg['thought_tokens']
                        c['answer_tokens']=seg['answer_tokens']
        if rid in rs:c['finish_ms']=round(rs[rid]['ms'],2)
    for k in ('first','last','proposed','verify'):
        if not allowed(data.get(k)):data[k]='uncategorized'
    data['evidence']={k:v for k,v in data.get('evidence',{}).items() if allowed({k:v})}
    if 'steps'in data:
        data['steps']={k:v for k,v in data['steps'].items() if allowed({k:v})}
    for c in data['calls']:
        if not allowed(c):
            for k,v in list(c.items()):
                if not allowed({k:v}):c.pop(k)
    # No clinical narrative or public question field is part of the schema.
    assert allowed(data),(x['kind'],[k for k,v in data.items()if not allowed({k:v})])
    return data
def export(prefix,rank_file,omit=None):
    assert re.fullmatch('atlas[a-z0-9]+',prefix)and re.fullmatch('round[a-z0-9]+_runs.json',rank_file)
    names=json.loads((Z/rank_file).read_bytes())['runs']
    omit=set(omit or ())
    assert omit<=names.keys()
    count=Counter();metrics={}
    dest=Z/(prefix+'.jsonl.gz')
    with gzip.open(dest,'xt',encoding='utf8',compresslevel=5)as output:
        for name in sorted(names.keys()-omit):
            r,z=collect(name)
            cfg=names[name]
            assert cfg['score']==r['summary']['final_points']
            assert not any(r['summary'][key]for key in ('calib_requests','locked_holdout_requests'))
            rows=[item(v)for v in z]
            assert len({v['id']for v in rows})==392
            assert sum(x['calls_total']for x in rows)==sum(t['calls']for t in cfg['subjects'].values())
            assert sum(x['tokens_total']for x in rows)==sum(t['tokens']for t in cfg['subjects'].values())
            for t in rows:
                print(json.dumps(dict(run=name,**t),separators=(',',':'),allow_nan=False),file=output)
                count.update(rows=1,instrumented=int(t['observed']),dropped=t['dropped']or 0,requests=t['calls_total'],tokens=t['tokens_total'])
            metrics[name]=dict(seed=cfg['seed'],score=cfg['score'],slot=cfg['slot'],settings=r['recipe']['settings'],
                         items=len(rows),logs=sum(int(v['observed'])for v in rows),source_sha256=hashlib.sha256((D/name/'dev28/dev_v41_details.jsonl').read_bytes()).hexdigest())
            if len(metrics)%20==0:print('processed',len(metrics),flush=True)
    result=dict(scope='Dev only. Status categories and counts, no response text. Requests without retained output can appear in dispatch records but are not counted as returned calls.',file=dest.name,summary=count,
                runs=metrics,size=dest.stat().st_size,sha=hashlib.sha256(dest.read_bytes()).hexdigest())
    assert not count['dropped']
    with (Z/(prefix+'.json')).open('x')as fp:json.dump(result,fp,indent=2)
    print(dict(count),dest.name,result['size'],result['sha'])
if __name__=='__main__':
    assert __debug__ and Path.cwd()==D
    previous=set()
    for p in sys.argv[3:]:
        assert re.fullmatch('atlas[a-z0-9]+.json',p)
        previous.update(json.loads((Z/p).read_bytes())['runs'])
    export(sys.argv[1],sys.argv[2],previous)
