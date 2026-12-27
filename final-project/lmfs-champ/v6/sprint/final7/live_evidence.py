"""Count observed native student events on both sides of a local three-game rehearsal."""
from pathlib import Path
import json,sys,hashlib,collections,os
Z=Path(__file__).resolve().parent
D=Z.parent;W=D.parent
def main(trial):
    assert trial.startswith('v7final') and trial.isalnum()
    out=W/('protocol_'+trial)
    meta=json.loads((W/('candidate_v6_'+trial)/'candidate.json').read_bytes())
    traces=json.loads((out/'trace_summary.json').read_bytes())
    game=traces['match_summary']
    paths=[W/game['logdir']/'decision-traces',out/'peer-traces']
    total=collections.Counter();by_kind=collections.defaultdict(collections.Counter);hashes=[]
    for d in paths:
        assert d.resolve().is_relative_to(W)
        fs=sorted(d.glob('trace-*.jsonl'));assert len(fs)==3
        for p in fs:
            hashes.append(hashlib.sha256(p.read_bytes()).hexdigest())
            events=list(map(json.loads,p.read_bytes().splitlines()))
            assert events[-1]['event']=='sealed'and events[-1]['complete']and not events[-1]['dropped']
            log=collections.Counter()
            starts={};ends={};actions={};continuations={}
            for evt in events:
                k=evt['event'];x=evt.get('data',{})
                if k=='model_begin':starts[x['request']]=x
                if k=='model_end':ends[x['request']]=x
                if k=='native_action':actions[x['request']]=x
                if k=='native_resume':continuations[x['request']]=x
            assert starts.keys()==ends.keys()
            for rid,s in starts.items():
                if s.get('student_native'):
                    e=ends[rid];log['native_requests']+=1
                    if e.get('status')=='ok':
                        assert 'visible_text'in e
                        log['recorded_returns']+=1
                    else:log['request_'+e['status']]+=1
            for evt in events:
                k=evt['event'];x=evt.get('data',{})
                if k=='native_failure':log['failures']+=1
                if k!='native_segment':continue
                kind=x['kind_name'];log['segments']+=1;by_kind[kind][x['state']]+=1
                if x['state']!='closed':continue
                rid=x.get('continuation')or x.get('preview')
                assert rid in ends and starts[rid]['student_native']and ends[rid]['status']=='ok'
                assert x['thought_tokens']>0 and x['answer_tokens']>0
                assert '</think>'in ends[rid]['visible_text']
                log['closed']+=1
                if x['after_view']:
                    first=x['preview'];assert x['forwarded']and first in actions and rid in continuations
                    assert continuations[rid]['prior']==first and continuations[rid]['image_count']==2 and continuations[rid]['template_open']
                    assert actions[first]['prefix_preserved']and x['action']in 'ABCDEFGHI'and x['view_sha']!=x['original_sha']
                    log['two_image_closed']+=1;by_kind[kind]['two_image_closed']+=1
            total.update(log)
    assert len(set(hashes))==6
    assert not total['failures']and not total['request_error']
    result=dict(scope='Local practice only. Both participants share one deployed student. No prompts or response strings exported.',trial=trial,
        native_enabled=meta['settings'].get('V82_ON')=='1',model_selects_from_nine=meta['settings'].get('V82_PICK')=='1',
        trace_files=len(hashes),trace_sha=hashes,counters=total,by_kind=by_kind,weight=meta['weights_sha256'])
    with (Z/'practice_native.json').open('x')as f:json.dump(result,f,indent=2)
    print('checked',total)
if __name__=='__main__':os.umask(0o077);main(sys.argv[1])
