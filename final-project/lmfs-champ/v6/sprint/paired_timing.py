"""Aggregate the authorized frozen Dev reports. No backend access. Never return per-item content."""
import json,statistics,sys,math,os,hashlib
from pathlib import Path
from collect import collect,compare
D=Path(__file__).resolve().parent
assert D.name=='sprint7'
os.chdir(D)
def timing(run):
    report,rows=run
    r=report['recipe'];s=report['summary'];m=report['metadata']
    assert s['total']==448 and m['vllm_version']=='0.35.0'
    assert not s['calib_requests'] and not s['locked_holdout_requests']
    assert len(m['cancel_pressure'])==5 and all(t['running_requests_after']==0 and t['cancelled'] for t in m['cancel_pressure'])
    def split(arr):
        a={}
        for field in ('fast_ms','final_ms'):
            x=sorted(t[field] for t in arr)
            a[field]=dict(p50=round(statistics.median(x),2),p95=round(x[math.ceil(.95*len(x))-1],2),max=round(x[-1],2))
        a.update(correct=sum(x['final_grade']=='correct' for x in arr),empty=sum(not x['final'] for x in arr),
            changed=sum(x['fast']!=x['final'] for x in arr),requests=sum(len(x['requests']) for x in arr))
        return a
    return dict(model=r['model'],weight=m['model_checkpoint_hash'],slot=r['slot'],version=r['version'],
        seed=r['seed'],settings=r['settings'],questions=r.get('questions_in_flight',4),profile=r.get('profile'),
        score=s['final_points'],errors={k:s['error_tag_counts'].get(k,0) for k in ['TIMEOUT','BACKEND_ERROR']},
        http400=s['http_400_count'],peak_mib=m['peak_observed_gpu_mib'],seconds=m['inference_seconds'],primary=split(rows),
        per_kind={k:split([x for x in rows if x['kind']==k]) for k in report['by_kind']})
def run(out):
    assert out.parent==D and not out.exists() and out.suffix=='.json'
    data={};details={}
    for d in sorted(D.glob('*/report.json')):
        tag=d.parent.name
        if tag not in ('ma_full','ma_repeat','mb_full','mb_repeat','batch_b','gb_repeat','facts_b','mb_control_2','mb_shared_2',
          'mb_shared_4','mc_full','md_full','fast_arc','fast_arc_rep','ref_a','ref_b','fix_a','fix_b2','fix_b','shared_p305','shared_p305_2',
          'mb_tail','mb_tuning','mb_tuning2','mb_overlay','shared_retest'):continue
        one=collect(tag)
        if not one:continue
        details[tag]=one;data[tag]=timing(one)
    pairs={}
    for a,b in [('ma_full','mb_full'),('ma_repeat','mb_repeat'),('batch_b','mb_full'),('gb_repeat','mb_repeat'),
                ('batch_b','facts_b'),('mb_control_2','mb_shared_4'),('mb_control_2','mb_shared_2'),('mb_shared_2','mb_shared_4'),
                ('mb_shared_4','mc_full'),('mb_shared_4','md_full'),('mc_full','md_full'),('ref_a','fast_arc'),('ref_b','fast_arc_rep'),
                ('shared_p305_2','shared_p305'),('mb_shared_4','mb_tail'),
                ('mb_shared_4','mb_tuning'),('mb_shared_4','mb_overlay'),('mb_tail','mb_overlay'),
                ('shared_retest','mb_tuning2')]:
        if a not in details or b not in details:continue
        u=data[a];v=data[b]
        d=compare(details[a],details[b])
        if b in ('mb_tuning','mb_tuning2'):
            assert d['same_weight'] and d['same_seed'] and u['questions']==v['questions']==2
            assert u['profile']==v['profile'] and u['version']==v['version']=='fix04'
            assert v['settings']==dict(u['settings'],V7_CAST_ALT='1',V7_POEM_ALT='1',
                V7_RIDDLE_ALT='1',V7_MATH_FACTS='1',V7_CODE_ALT='1')
        if a.startswith('mb_') and b.startswith('mb_') and 'tuning' not in b:
            assert d['same_weight'] and d['same_seed'] and u['slot']==v['slot']
            left=details[a][0]['recipe']['runtime'];right=details[b][0]['recipe']['runtime']
            edits={k for k in left.keys()|right.keys() if left.get(k)!=right.get(k)}
            d['runtime_diff']=sorted(edits)
            if b in ('mb_tail','mb_overlay'):
                assert edits==({'harness/math_tail.py','harness/solvers.py'} if a=='mb_shared_4' else set())
                assert u['profile']==v['profile'] and u['questions']==v['questions']==2
                assert v['settings']==dict(u['settings'],V7_MATH_TAIL='1',
                    **({'V7_MATH_MAIN224':'1'} if b=='mb_overlay' else {}))
            else:
                assert not edits and u['settings']==v['settings']
        d['same_qa_concurrency']=u['questions']==v['questions']
        d['same_settings']=u['settings']==v['settings']
        d['same_slot']=u['slot']==v['slot']
        pairs[a+'__to__'+b]=d
    with out.open('x') as f:json.dump(dict(runs=data,paired=pairs),f,indent=2)
    print(len(data),len(pairs),hashlib.sha256(out.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':run(D/sys.argv[1])
