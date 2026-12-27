"""Offline release-evidence checks. Do not load any question-bank files."""
from pathlib import Path
import json,hashlib,math,collections,zipfile
ROOT=Path(__file__).resolve().parent
P=ROOT/'evidence'
def read(f):
    return json.loads((P/f).read_text('utf8'))
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check():
    d=read('qualification/decision.json')
    assert d['candidate']=='B4E2' and d['reference']=='A3'
    candidates=read('review7/frozen.json')
    for key,tag in [('candidate','B4E2'),('reference','A3')]:
        assert candidates[key]['sha']==d['summary'][tag]['sha']
        rows=list(map(json.loads,(P/'review7'/(key+'.jsonl')).open(encoding='utf8')))
        assert len(set(r['id'] for r in rows))==len(rows)==70
        assert all(r['model'].endswith('/'+candidates[key]['folder']+'/merged') for r in rows)
    summaries={}
    for tag,meta in d['summary'].items():
        p=meta['folder']
        m=read(p+'/merge.json')
        assert not m['residual_lora'] and m['comparison']['argmax_rate']==1
        assert m['merged']['files']['model.safetensors']==meta['sha']
        j=read(p+'/dev28/dev_v41_summary.json')
        indices=set(j['unique_ids'])
        assert len(indices)==448 and not j['calib_requests'] and not j['locked_holdout_requests']
        assert j['snapshot']=='local_bank_sha256' and j['http_400_count']==0
        v={k:item['final_correct'] for k,item in j['by_kind'].items() if k!='object'}
        score=sum(n*(15 if k in ('code','cast') else 10) for k,n in v.items())/28
        assert math.isclose(score,meta['score']) and v==meta['kinds']
        summaries[tag]=round(score,3)
    rb=read('b4_run/report.json')
    assert len({r['after'] for r in rb['records']})==1 and rb['loaded_lora_tensors']==400 and rb['step']==400
    for rec in rb['records']:
        assert len(rec['steps'])==400 and all(math.isfinite(i['loss']) and math.isfinite(i['grad_norm']) for i in rec['steps'])
    agent=P/'candidate_v5_B4E2'
    manifest=agent/'manifest.sha256'
    assert sha(manifest)=='c644e734f5552f2701552fc9132fa4ff4395ee2de920c6fd90bf6e356a4bfc79'
    rows=[l.split() for l in manifest.read_text().splitlines()]
    assert len(rows)==27
    for h,name in rows:
        if name=='model/model.safetensors':
            assert h==candidates['candidate']['sha']
        else:assert sha(agent/name)==h
    smoke=(P/'qualification/smoke.log').read_text()
    assert 'closed and verified' in smoke and 'nonempty HTTP 200' in smoke
    assert sum(': OK' in line for line in smoke.splitlines())==27
    live=read('qualification/gates.json')
    assert live['cards']==48 and live['health'] and live['cast_submitted']==6
    assert not live['illegal'] and not live['timeouts'] and not live['paid']
    assert all(live['ports_closed'].values()) and live['role_pass']
    games=read('obj_b4e2_full/summary.json')
    assert games['total_games']==games['valid_games']==192 and not games['scoring_errors'] and not games['leakage_errors']
    assert '978 passed' in (ROOT/'qualification_test.log').read_text(encoding='utf-8-sig')
    print('Evidence verified',summaries,'remote manifest 27/27, local nonweight files 26/26')
    print('CodeT gate:',live['code_gate'],'unclaimed:',live['no_buzz'])
if __name__=='__main__':check()
