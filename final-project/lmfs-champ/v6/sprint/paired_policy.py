"""Averages over two seeds, bootstrap clustered by frozen bank, no per-question input or routing."""
from pathlib import Path
from random import Random
import statistics, json, hashlib
D=Path(__file__).resolve().parent
def setup():
    p=D/'gen2_matrix_6.json';r=json.loads(p.read_bytes())['runs']
    groups={'shared':['shared_retest','mb_shared_4'],'extra':['mb_tuning2','mb_tuning']}
    kinds='poem math arc cast code picture riddle'.split()
    summary={};samples={}
    first=r['mb_shared_4']
    # Per-device wrappers differ in the explicit allowed GPU, its monitoring index and messages.
    launches={4:'688c086ca519b5073808282239788bfce43812458581310f47ce35076467d56a',
              5:'45edfcee0ce775edb9c20d84f4a25bcfa1490863ebdc73d60dc8c265710ecd6f'}
    for arm,tags in groups.items():
        a,b=[r[name] for name in tags]
        assert [z['recipe']['seed'] for z in [a,b]]==[6101,6102]
        assert a['recipe']['settings']==b['recipe']['settings']
        assert a['recipe']['slot']==b['recipe']['slot']==(5 if arm=='shared' else 4)
        for z in (a,b):
            s=z['summary']
            assert z['metadata']['model_checkpoint_hash']==first['metadata']['model_checkpoint_hash']
            assert z['recipe']['profile']==first['recipe']['profile'] and z['recipe']['questions_in_flight']==2
            pinned=dict(first['recipe']['runtime'])
            pinned['serving/launch_vllm.py']=launches[z['recipe']['slot']]
            assert z['recipe']['runtime']==pinned and z['recipe']['version']=='fix04'
            assert s['total']==448 and s['independent_total']==392 and not s['http_400_count']
            assert not s['calib_requests'] and not s['locked_holdout_requests']
            assert not s['error_tag_counts'].get('TIMEOUT',0) and not s['error_tag_counts'].get('BACKEND_ERROR',0)
            assert len(z['by_bank'])==28 and z['by_bank'].keys()==first['by_bank'].keys()
            assert all(t['count']==56 and not t['empty'] for t in z['by_kind'].values())
        samples[arm]={k:(a['by_bank'][k]+b['by_bank'][k])/2 for k in a['by_bank']}
        counts={k:[z['by_kind'][k]['final_correct'] for z in (a,b)] for k in kinds}
        overall=statistics.mean(samples[arm].values())
        assert abs(sum(statistics.mean(v)*(15 if k in ('cast','code') else 10) for k,v in counts.items())/28-overall)<1e-8
        summary[arm]=dict(tags=tags,slot=a['recipe']['slot'],scores=[z['summary']['final_points'] for z in (a,b)],hits=counts,mean=overall,
            per_bank_gap_to_110=110-overall,primary_p95_ms=[z['primary_p95'] for z in (a,b)],
            whole_peak_mib=[z['metadata']['peak_observed_gpu_mib'] for z in (a,b)],
            model_calls=[z['metadata']['dev_model_requests'] for z in (a,b)])
    delta=[x-samples['shared'][k] for k,x in samples['extra'].items()]
    rng=Random(6102)
    boot=sorted(statistics.mean(rng.choices(delta,k=28)) for _ in range(10000))
    res=dict(input_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),banks=28,seeds=[6101,6102],comparisons=summary,
      paired_points=statistics.mean(delta),cluster95=[boot[249],boot[9749]],
      banks_improved=sum(x>0 for x in delta),banks_worse=sum(x<0 for x in delta),
      scope='Dev only. Average two seeds within each bank before resampling. Different physical 5090 by arm. No independent blind claim.')
    print(json.dumps(res,ensure_ascii=False))
    out=D/'paired_policy.json'
    with out.open('x') as f:json.dump(res,f,indent=2)
if __name__=='__main__':setup()
