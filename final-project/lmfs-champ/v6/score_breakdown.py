"""Aggregate stored Dev-only results. No new requests, execution of candidate code or exports of individual questions."""
from pathlib import Path
import json, hashlib, sys, statistics, collections
from collections import Counter
W=Path('/sata/public/zhw/lmfs-v6')
V=W.parent/'lmfs-v5'
sys.path.insert(0,str(V))
from eval import eval_dev as E

def read(p):return json.loads(p.read_text('utf8'))
def correct(r):return r['final_grade']=='correct'
weights={'poem':10,'math':10,'arc':10,'cast':15,'picture':10,'code':15,'riddle':10}
def main():
    assert Path(E.__file__).resolve().parent==V/'eval'
    assert hashlib.sha256(Path(E.__file__).read_bytes()).hexdigest()=='1ec444a3f8036b9aec66e655cb39a9c699efc7a702c52cca75f43aecc5949d3f'
    cards=dict(E.read_dev('dev',V/'contracts/split_manifest.json',V/'benchmark/banks'))
    assert len(cards)==448
    ids={k:[i for i,c in cards.items() if c['kind']==k] for k in weights}
    assert all(len(a)==56 for a in ids.values())
    def take(t):
        base={'b4':W/'ref_b4','a3':W/'ref_a3'}.get(t,W/t)
        d=base/'dev28'
        s=read(d/'dev_v41_summary.json')
        assert s['snapshot']=='local_bank_sha256' and s['total']==448 and s['independent_total']==392
        assert s['calib_requests']==s['locked_holdout_requests']==0 and set(s['unique_ids'])==cards.keys()
        r={x['id']:x for x in map(json.loads,(d/'dev_v41_details.jsonl').open(encoding='utf8')) if x['kind'] in weights}
        assert len(r)==392 and all(cards[i]['kind']==x['kind'] for i,x in r.items())
        assert abs(sum(weights[x['kind']] for x in r.values() if correct(x))/28-s['final_points'])<1e-8
        return r
    sets={k:take(k) for k in ('p305t_title','p305t_title_rep','p305_route','p2_choice_rep','b4','a3','p305t_anchor','p305t_anchor_rep')}
    a,b=sets['p305t_title'],sets['p305t_title_rep']
    def outcomes(k):
        pool=ids[k]
        one,two=({i for i in pool if correct(r[i])} for r in (a,b))
        both=one&two
        neither=set(pool)-one-two
        paired={}
        for t,x in sets.items():
            ok={i for i in pool if correct(x[i])}
            paired[t]=dict(n=len(ok),extra_vs_first=len(ok-one),lost_vs_first=len(one-ok),both_miss_recovered=len(ok&neither),both_correct_lost=len(both-ok))
        return dict(both_correct=len(both),first_only=len(one-two),repeat_only=len(two-one),both_uncredited=len(neither),
            both_review=sum(a[i]['final_grade']==b[i]['final_grade']=='review' for i in pool),
            compare=paired,mean_points=(len(one)+len(two))*weights[k]/56,
            mean_left=(112-len(one)-len(two))*weights[k]/56)
    overall={k:outcomes(k) for k in weights}
    def eval_run(r):
        z=Counter()
        for i in ids['cast']:
            c=cards[i];x=r[i];m=x['diagnostics']['cast_multi']
            scores=m['label_scores']
            order=sorted(scores,key=scores.get,reverse=True)
            assert len(order)==9
            ranks=[j for j,n in enumerate(order,1) if E.grade(c,n,None)[0]=='correct']
            assert len(ranks)==1
            rank=ranks[0]
            assert correct(x)==(rank==1)
            z['cast_2nd_unanimous']+=int(rank==2 and m['agreement_3way']==3)
            z['cast_2nd_disagree']+=int(rank==2 and m['agreement_3way']<3)
            z['cast_top1']+=int(rank==1)
            z['cast_top2']+=int(rank<=2)
            z['cast_top3']+=int(rank<=3)
            z['cast_all_agree']+=int(m['agreement_3way']==3)
            z['cast_agree_right']+=int(m['agreement_3way']==3 and correct(x))
            z['cast_any_vote_correct']+=int(any(E.grade(c,n,None)[0]=='correct' for n in m['per_shift_top1']))
        for i in ids['math']:
            c=cards[i];x=r[i];m=x['diagnostics'].get('v6_verify',{}).get('meta',{})
            opts=[str(e['value']) for e in m.get('clusters',[]) if e.get('value') is not None]+[x['fast'],x['final']]
            ok=any(t and E.grade(c,t,None)[0]=='correct' for t in opts)
            conflict=bool(m.get('conflict'))
            z['math_conflict_has_candidate_missed']+=int(conflict and ok and not correct(x))
            z['math_fast_right_but_lost']+=int(x['fast_grade']=='correct' and not correct(x))
            z['math_conflict']+=int(conflict)
            z['math_conflict_correct']+=int(conflict and correct(x))
            z['math_logged_any_correct']+=int(ok)
            z['math_missed_with_correct_candidate']+=int(ok and not correct(x))
            z['math_missed_without_correct_candidate']+=int(not ok)
        for i in ids['arc']:
            x=r[i];cpu='arc_cpu_solver' in x['diagnostics']
            z['arc_cpu' if cpu else 'arc_others']+=1
            z['arc_cpu_correct' if cpu else 'arc_others_correct']+=int(correct(x))
        for i in ids['poem']:
            x=r[i];q='prefix' if E.pp.extract_poem_skeleton(cards[i]['prompt']).has_prefix_blanks else 'suffix'
            z['poem_'+q]+=int(correct(x))
            z['poem_blank']+=int(not x['final'])
        for k in ['riddle','picture']:
            z[k+'_same_response_uncredited']+=sum(a[i]['final']==b[i]['final'] and not correct(a[i]) and not correct(b[i]) for i in ids[k])
        return dict(z)
    assert read(W/'p305t_title/dev28/dev_v41_run.json')['model_checkpoint_hash']==read(W/'p305t_title_rep/dev28/dev_v41_run.json')['model_checkpoint_hash']
    assert (W/'p305t_title/settings.txt').read_text()==(W/'p305t_title_rep/settings.txt').read_text()
    banks=sorted({k.rsplit('-',1)[0] for k in a})
    assert len(banks)==28
    def score_bank(x,name):return sum(weights[r['kind']] for i,r in x.items() if i.rsplit('-',1)[0]==name and correct(r))
    def totals(x):
        pts=[score_bank(x,n) for n in banks]
        return dict(min_points=min(pts),max_points=max(pts),n110=sum(p>=110 for p in pts),median=statistics.median(pts),mean=statistics.mean(pts))
    by_set={t:totals(x) for t,x in sets.items()}
    avg=[(score_bank(a,n)+score_bank(b,n))/2 for n in banks]
    return dict(scope='frozen local Dev 28. Two P305T runs, same 392 primary questions. Logged options only. No model calls.',
         by_kind=overall,profiles=[eval_run(q) for q in (a,b)],by_run=by_set,average_bank=dict(at_least_110=sum(s>=110 for s in avg),
          median=statistics.median(avg),min_points=min(avg),max_points=max(avg),both_at_least_110=sum(min(score_bank(a,n),score_bank(b,n))>=110 for n in banks)))
if __name__=='__main__':print(json.dumps(main(),ensure_ascii=False))
