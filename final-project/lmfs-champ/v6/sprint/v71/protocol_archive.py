"""Read-only verified candidate snapshot. The archive never contains model weights, tokenizer or raw traces."""
from pathlib import Path
import hashlib,sys,json,zipfile,os
from worker import HOUSE,sha,valid_name
def export(trial):
    assert trial=='vh71_live'
    w=HOUSE.parent
    d=w/('candidate_v6_'+trial)
    q=w/('protocol_'+trial+'_recheck')
    assert (q/'exit').read_text().strip()=='done 0'
    res=json.loads((q/'trace_summary.json').read_text())
    s=res['match_summary']
    e=res['events']
    assert e['connected']==e['sealed']==6 and e['model_begin']==e['model_end']
    assert s['health'] and s['ports_closed'] and not s['timeouts'] and not s['illegal'] and not s['paid'] and not s['other_protocol_errors']
    m=json.loads((d/'candidate.json').read_text())
    assert m['weights_sha256']==s['weights']
    r=json.loads((HOUSE/valid_name(m['dev_tag'])/'report.json').read_text())
    assert r['summary']['total']==448 and r['summary']['calib_requests']==r['summary']['locked_holdout_requests']==0
    assert m['settings']==r['recipe']['settings'] and r['recipe']['model']==m['weight_origin']
    fp={n:h for h,n in [x.split('  ',1) for x in (d/'manifest.sha256').read_text().splitlines()]}
    assert fp['model/model.safetensors']==m['weights_sha256']
    payload={}
    for n,h in fp.items():
        assert not n.startswith('/') and '..' not in Path(n).parts and sha(d/n)==h
        if n.startswith('model/'):continue
        assert n.endswith(('.py','.json','.jinja','.sh'))
        if '/' in n:assert h==r['recipe']['runtime'][n]
        payload['runtime/'+n]=(d/n).read_bytes()
    payload['runtime/manifest.sha256']=(d/'manifest.sha256').read_bytes()
    for name in ('trace_summary.json','result.json','probe.json'):
        payload['evidence/'+name]=(q/name).read_bytes()
    first=w/('protocol_'+trial)
    assert not (first/'matches.log').exists() and 'AssertionError' in (first/'check.log').read_text()
    payload['evidence/initial_probe.json']=json.dumps(dict(stage="pre-match",origin="unframed synthetic completion",nonempty=False,
        status="failed",script_sha256=sha(first/'accept_trace.py'),log_sha256=sha(first/'check.log'),
        recheck_sha256=sha(q/'accept_recheck.py')),indent=2).encode()
    payload['evidence/profile.json']=(HOUSE/(trial+'_profile.json')).read_bytes()
    if r['recipe'].get('profile'):
        f=w/s['logdir']/'shared_profile.json'
        assert json.loads(f.read_text())==r['recipe']['profile']
        payload['evidence/shared_profile.json']=f.read_bytes()
    payload['evidence/dev.json']=json.dumps(r,indent=2).encode()
    archive=HOUSE/(trial+'_qualified.zip')
    with zipfile.ZipFile(archive,'x') as z:
        for n,b in sorted(payload.items()):
            item=zipfile.ZipInfo(n,(2026,12,24,16,0,0))
            item.create_system=3
            item.external_attr=(0o100700 if n.endswith('.sh') else 0o100600)<<16
            z.writestr(item,b,compress_type=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(len(payload),archive.name,sha(archive),m['weights_sha256'],flush=True)
if __name__=='__main__':export(sys.argv[1])
