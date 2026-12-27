"""Post-hoc Dev and local match counts. Writes aggregates only, never makes a model request."""
from pathlib import Path
from collections import Counter
import json,sys,hashlib,unicodedata
W=Path('/sata/public/zhw/lmfs-v6')
V=W.parent/'lmfs-v5'
sys.path.insert(0,str(V))
from eval import eval_dev as ev
def read(p):return json.loads(p.read_text())
def dev(tag,cards):
    d=W/tag/'dev28'
    s=read(d/'dev_v41_summary.json')
    run=read(d/'dev_v41_run.json')
    assert run['model_checkpoint_hash']=='c3bd27d9a4ec13dd38f0fda51269064b270c22573f28646f2af00f2e8b3ae5d3'
    assert s['total']==448 and s['snapshot']=='local_bank_sha256' and set(s['unique_ids'])==cards.keys()
    assert s['calib_requests']==s['locked_holdout_requests']==0
    rows=[r for r in map(json.loads,(d/'dev_v41_details.jsonl').open()) if r['kind']!='object']
    assert len(set(r['id'] for r in rows))==len(rows)==392
    result={}
    for k in ('math','riddle','picture','arc','cast','code','poem'):
        group=[r for r in rows if r['kind']==k]
        requests=[q for r in group for q in r['requests']]
        gens=[q for q in requests if q.get('token_ids')]
        result[k]=z=dict(n=len(group),generated=len(gens),output_tokens=sum(len(q['token_ids']) for q in gens),
            tagged=sum('<think>' in q.get('text','') or '</think>' in q.get('text','') for q in gens),
            stages=Counter(q['stage'] for q in requests), nonempty_fast=sum(bool(r['fast']) for r in group))
        if k=='math':
            a=Counter()
            for r in group:
                m=r['diagnostics']['v6_verify']['meta']
                cl=m['clusters'];top=m['verify_decision']
                correct=r['final_grade']=='correct'
                options=[x['value'] for x in cl]+[r['fast'],r['final']]
                has=any(v and ev.grade(cards[r['id']],v,None)[0]=='correct' for v in options)
                if m.get('conflict'):
                    a['conflict']+=1;a['picked']+=correct;a['available']+=has
                if top.startswith('split_2_2_'):
                    a['split']+=1
                    a['actual_1_1']+=int([len(x['sources']) for x in cl]==[1,1])
                if top=='split_2_2_top':
                    a['split_top']+=1
                    a['kept_fast']+=r['fast']==r['final']
                    a['first_right']+=correct
                    a['cluster_top_right']+=ev.grade(cards[r['id']],cl[0]['value'],None)[0]=='correct'
                if not m.get('conflict') and r['fast']!=r['final']:
                    a['changed_without_flag']+=1
                    a['changed_without_flag_wrong']+=not correct
            z['detail']=a
        if k=='poem':
            a=Counter()
            for r in group:
                q=ev.pp.extract_poem_skeleton(cards[r['id']]['prompt'])
                side='prefix' if q.has_prefix_blanks else 'suffix'
                if r['final_grade']!='correct':
                    a[side+'_miss']+=1
                    a[side+'_empty']+=not bool(r['final'])
                    a[side+'_no_verifier']+=not bool(r['diagnostics'].get('v6_verify'))
                    a[side+'_only_fast']+=len(r['requests'])==1
            z['detail']=a
        if k=='arc':
            z['cpu']=sum('arc_cpu_solver' in r['diagnostics'] for r in group)
            z['program_path']=sum('programs' in r['diagnostics'] for r in group)
        if k=='code':
            z['decisions']=Counter(r['diagnostics'].get('v6_verify',{}).get('meta',{}).get('replace_reason','none') for r in group)
    return result

def matches(tag):
    d=W/tag
    result={}
    assert read(d/'result.json')['cards']==48
    for record in read(d/'report.json'):
        assert record['bank'] in ('01','03','06')
        evs=read(d/(record['bank']+'.json'))['events']
        for c in record['cards']:
            g=result.setdefault(c['kind'],Counter())
            g['cards']+=1
            for a in ['correct','answer','ask','help','wrong']:g[a]+=c['counts'].get(a,0)
            events=[e for e in evs if e['number']==c['number']]
            answers=[e for e in events if e['action']=='answer']
            if len(answers)==2 and c['kind']!='object':
                g['second_chance']+=1
                g['repeated_exact']+=answers[0]['value']==answers[1]['value']
                g['repeated_norm']+=ev.norm(answers[0]['value'])==ev.norm(answers[1]['value'])
            if c['kind']=='object':
                g['reached_turn20']+=any(e.get('turn')==20 for e in events)
                verdicts=Counter(e['action'] for e in events if e['action'] in ('yes','no','inappropriate'))
                g.update(verdicts)
    return result

if __name__=='__main__':
    assert hashlib.sha256(Path(ev.__file__).read_bytes()).hexdigest()=='1ec444a3f8036b9aec66e655cb39a9c699efc7a702c52cca75f43aecc5949d3f'
    cards=dict(ev.read_dev('dev',V/'contracts/split_manifest.json',V/'benchmark/banks'))
    results=dict(dev={k:dev(k,cards) for k in ('p305t_title','p305t_title_rep')},matches={k:matches(k) for k in ['live_p305t_title','audit_title']})
    print(json.dumps(results))
