"""Lossless joins stay server-side. Export categorical per-item evidence, never answers or raw content."""
from rank import D,Z,ident,collect,hit,stats
from decimal import Decimal
import json,hashlib,collections,gzip,sys,re,statistics,math
def extract(source,*keys):
    return {k:source[k]for k in keys if k in source and isinstance(source[k],(bool,str,float,int,type(None)))}
def eq(x,y):
    try:return Decimal(str(x))==Decimal(str(y))
    except ArithmeticError:return False
def sanitize(x):
    diag=x['diagnostics'];k=x['kind']
    q=diag.get('z7',{})
    events=q.get('events',[])
    by=lambda key:[e['fields']for e in events if e['event']==key]
    one=lambda key:next(iter(by(key)),{})
    latest=one('final_decision')
    proposal=diag.get('verify',{})
    v=proposal.get('meta')or{}
    evidence=extract(v,'verify_decision','raw_ast_valid','submitted_ast_valid','valid_candidates','replaced_c0','replace_reason',
                     'facts_verified','numeric_evidence_count','vote_shape','pre_vote_decision','conflict','policy','margin',
                     'valid_orders','disagreement','agreement_3way','missing_orders','top2_stable','fusion_reason','tests_passed','tests_total')
    if k=='code':
        evidence['checks']={a:b for a,b in (v.get('tests_used')or{}).items()if isinstance(b,(bool,int))}
        evidence.update(extract(v.get('diagnostics')or{},'duplicate_asts','public_passed','protected_source','replaced_c0'))
    if k=='cast':evidence.update(extract(diag.get('cast_multi')or{},'valid_orders','missing_orders','agreement_3way','jsd','disagreement','margin'))
    if k=='poem':evidence['missing_chars']=diag.get('missing_chars')
    if k=='arc':evidence.update(extract(one('arc_d4'),'attempts','valid_votes','winner_votes','keep_prior'))
    links={v['request']:v for v in by('calc_link')}
    dispatch={r['request']:r for r in by('dispatch')}
    replies={r['request']:r for r in by('response')}
    retained={r.get('request_id'):r for r in x['requests'] if r.get('request_id')}
    tail={s['request_id']:s for a in by('math_tail')for s in a.get('slots',[])}
    ids=list(dict.fromkeys(list(dispatch)+list(retained)+list(links)))
    zoom_ids={v.get('request')for v in by('visual_result')if v.get('request')}
    branches={a['source']:a for a in by('math_branch')}
    asts={};rows=[];early=[]
    clusters=v.get('clusters',[]) if k=='math'else []
    memberships={s:(i,c)for i,c in enumerate(clusters)for s in c.get('sources',[])}
    for j,rid in enumerate(ids):
        d=dispatch.get(rid,{});o=replies.get(rid,{});a=retained.get(rid,{})
        l=links.get(rid,{})
        r=dict(order=d.get('order',j+1),stage=a.get('stage',o.get('stage')),sent=True if d else None,
          limit=d.get('limit',a.get('max_tokens')),tokens=len(a.get('token_ids',[])) if a else o.get('tokens'),
          finish=a.get('finish_reason',o.get('finish')),temperature=d.get('temperature'),seed=d.get('seed'),
          view=l.get('view','zoom' if rid in zoom_ids else 'image' if d.get('image_sha')else 'text'if d else None),
          ms=round(a.get('elapsed_ms',0),2)if a else None,status=tail.get(rid,{}).get('status',o.get('status','returned' if a else 'absent')))
        if l:
            slot=l['slot'];source='CALC'+str(slot)
            b=branches.get(source,{})
            if d:assert d['prompt_sha']==l['prompt_sha']
            if 'ast_hash'in b:asts.setdefault(b['ast_hash'],len(asts))
            entry=memberships.get(source)
            checks=[c.get('status')for c in by('calc_sandbox')if c.get('code_hash')and c['code_hash']==b.get('code_hash')]
            r.update(slot=slot,ast=asts.get(b.get('ast_hash')),checked=checks,check=b.get('status'),duplicate=b.get('duplicate_of'),
                     cluster=entry[0]if entry else None,agrees_with_final=eq(entry[1].get('value'),x['final'])if entry else None)
            if not b:r['disposition']='not_evaluated'
            elif b.get('status')!='valid':r['disposition']=b.get('status')
            elif entry:r['disposition']='matches_final' if r['agrees_with_final']else 'dissent'
            else:r['disposition']='not_clustered'
        if k=='math'and (r['stage']=='fast' or l.get('slot')in (0,1)):
            early.append((r.get('slot',-1),d.get('prompt_sha'),d.get('image_sha'),r['seed'],r['limit'],r['finish'],o.get('response_sha')))
        rows.append(r)
    for r in x['requests']:
        if not r.get('request_id'):
            rows.append(dict(stage=r.get('stage'),ms=round(r.get('elapsed_ms',0),2),limit=r.get('max_tokens'),tokens=None))
    trigger=one('trigger');plan=one('branch_plan')
    inspect=one('flex_budget')
    if not inspect:inspect=next((a for a in diag.get('v71',[])if a.get('event')=='flex_budget'),{})
    steps=dict(mode=inspect.get('mode'),reason=inspect.get('reason',plan.get('reason')),view=plan.get('view'),skipped=plan.get('skipped'),
        limits=inspect.get('limits'),eligible=trigger.get('eligible'),support=trigger.get('support'),
        slots=trigger.get('slots'),seconds_before=trigger.get('available_ms'),left=inspect.get('left_ms'),
        facts=extract(one('math_facts'),'decision','calls','kind'),clusters=[dict(n=c.get('distinct_asts'),fast=c.get('has_fast'))for c in clusters])
    out=dict(id=ident(x['id']),bank=ident(x['id'].rsplit('-',1)[0]),kind=k,fast=x['fast_grade'],final=x['final_grade'],
        changed=x['fast']!=x['final'],fast_ms=round(x['fast_ms'],2),final_ms=round(x['final_ms'],2),
        first=diag.get('first_source'),last=diag.get('final_source'),verify=latest.get('verify'),remaining=latest.get('remaining_ms'),
        proposed=proposal.get('source'),accepted=proposal.get('selected'),observed=bool(events),dropped=q.get('dropped'),
        evidence=evidence,calls=rows,event_types=dict(collections.Counter(e['event']for e in events)))
    if k=='math':out.update(steps=steps)
    return out,tuple(sorted(early))
def write(label,tags):
    assert re.fullmatch(r'[a-z0-9_]+',label)
    results={};fingerprints={};reports={}
    for name in tags:
        assert re.fullmatch(r'[a-z0-9_]+',name)
        r,rows=collect(name)
        assert r['summary']['total']==448
        sanitized=[sanitize(x)for x in rows]
        results[name]={d['id']:d for d,s in sanitized}
        fingerprints[name]={d['id']:s for d,s in sanitized if d['kind']=='math'}
        assert len(results[name])==392
        assert len(fingerprints[name])==56
        total=collections.Counter()
        for d,t in sanitized:
            total.update(items=1,logs=int(d['observed']),dropped=int(d['dropped']or 0),
                linked=sum('slot'in c for c in d['calls']),check_matched=sum(bool(c.get('checked'))for c in d['calls']),
                first_to_wrong=int(d['fast']=='correct' and d['final']!='correct'),first_to_right=int(d['fast']!='correct' and d['final']=='correct'))
        reports[name]=dict(model=r['recipe']['model'],version=r['recipe']['version'],seed=r['recipe']['seed'],coverage=total,subjects=stats(rows))
    path=Z/(label+'.jsonl.gz')
    with gzip.open(path,'xt',encoding='utf8')as stream:
        for tag,data in results.items():
            for row in data.values():print(json.dumps(dict(run=tag,**row),separators=(',',':'),allow_nan=False),file=stream)
    matrix={}
    for key in ('a','b'):
        labels=['z7'+k+'_'+key for k in ('ff','fz','df','dz')]
        if any(t not in results for t in labels):continue
        sets=collections.defaultdict(list)
        for i in fingerprints[labels[0]]:
            p=[fingerprints[k][i] for k in labels]
            ds=[results[k][i]for k in labels]
            sets['all'].append(i)
            if len(set(p))!=1 or len(p[0])!=3 or any(v[-1] is None for v in p[0]):continue
            sets['prefix_identical'].append(i)
            s=[x['steps']for x in ds]
            if any(not x['slots'] for x in s)or any((x['reason'],x['slots'])!=(s[0]['reason'],s[0]['slots'])for x in s):continue
            sets['same_trigger'].append(i)
            if all(x['eligible']for x in s) and s[1]['view']==s[3]['view']=='zoom':
                sets['view_possible'].append(i)
                if s[2]['limits']==s[3]['limits']:sets['matched_view_budget'].append(i)
        def group(ids):
            data={}
            for tag in labels:
                rows=[results[tag][i]for i in ids]
                calls=[c for r in rows for c in r['calls'] if c.get('slot')in (2,3)]
                data[tag]=dict(hit=sum(r['final']=='correct'for r in rows),cuts=sum(c.get('finish')=='length'for c in calls),
                    returned=sum(c.get('status')in ('ok','completed')for c in calls),tokens=sum(c.get('tokens')or 0 for c in calls),
                    late=sum(c.get('status')in ('late','expired','skipped')for c in calls),
                    changed=sum(r['changed']for r in rows),view_cluster=sum(c.get('view')=='zoom' and c.get('cluster')is not None for c in calls))
            return dict(n=len(ids),arms=data,items=ids)
        matrix[key]={s:group(ids) for s,ids in sets.items()}
    manifest=dict(scope='Redacted instrumented Dev only. Absence of event is unknown. Scores never flow to serving. Offline same-trigger intersections exclude different initial generations.',runs=reports,matrix=matrix,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),rows=392*len(tags))
    with (Z/(label+'.json')).open('x')as f:json.dump(manifest,f,indent=2)
    print(label,manifest['rows'],manifest['sha256'])
    for n,v in reports.items():print(n,v['coverage'])
    print({k:{n:v['n']for n,v in z.items()}for k,z in matrix.items()})
if __name__=='__main__':write(sys.argv[1],sys.argv[2:])
