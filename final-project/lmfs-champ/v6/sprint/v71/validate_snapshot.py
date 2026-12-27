"""Verify the published runtime and aggregate report without using any device."""
from pathlib import Path
import hashlib, json, sys, zipfile, re

def audit(package,weights=None):
    with zipfile.ZipFile(package) as z:
        names=z.namelist()
        assert z.testzip() is None and len(names)==len(set(names))
        for n in names:
            assert not n.startswith('/') and '..' not in Path(n).parts and '\\' not in n
            assert not n.endswith(('.pt','.zip','.safetensors','.jsonl','.png','.jpg','.tgz'))
            if n.endswith('.py'):compile(z.read(n),n,'exec')
            if n.endswith('.json'):json.loads(z.read(n))
        sha=lambda n:hashlib.sha256(z.read(n)).hexdigest()
        get=lambda n:json.loads(z.read(n))
        if 'SHA256SUMS' in names:
            files={n:h for h,n in [x.split('  ',1) for x in z.read('SHA256SUMS').decode().splitlines()]}
            assert set(files)==set(names)-{'SHA256SUMS'}
            assert all(h==sha(n) for n,h in files.items())
        files={n:h for h,n in [x.split('  ',1) for x in z.read('runtime/manifest.sha256').decode().splitlines()]}
        assert set('runtime/'+n for n in files if not n.startswith('model/'))=={n for n in names if n.startswith('runtime/') and n!='runtime/manifest.sha256'}
        for n,h in files.items():
            assert re.fullmatch('[0-9a-f]{64}',h)
            if not n.startswith('model/'):assert h==sha('runtime/'+n)
            elif weights:
                path=Path(weights)/Path(n).relative_to('model')
                assert path.resolve().is_relative_to(Path(weights).resolve())
                with path.open('rb') as fp:assert hashlib.file_digest(fp,'sha256').hexdigest()==h
        cfg=get('runtime/candidate.json')
        dev=get('evidence/dev.json')
        assert get('evidence/initial_probe.json')['status']=='failed'
        assert get('evidence/probe.json')['contract_nonempty']
        run=dev['recipe'];summary=dev['summary']
        t=get('evidence/trace_summary.json');e=t['events']
        game=t['match_summary']
        assert game==get('evidence/result.json')
        assert game['weights']==cfg['weights_sha256']==files['model/model.safetensors']
        assert run['settings']==cfg['settings'] and run['model']==cfg['weight_origin'] and run['tag']==cfg['dev_tag']
        assert run['version']=='flex71' and run['model']=='vh71'
        assert all(cfg['settings'][flag]=='1' for flag in ('V71_FLEX','V71_IMAGES','V71_EXACT','V71_ARC_CHECK'))
        assert game['weights']=='3064e7f22a0dbbb5a3beab3d0ca8a6f04f1f5c5cf36f5231a1a7f21b5fa77ca5'
        assert summary['total']==448 and summary['independent_total']==392 and summary['snapshot']=='local_bank_sha256'
        assert not any(summary[n] for n in ('calib_requests','locked_holdout_requests','http_400_count'))
        assert not any(summary['error_tag_counts'].get(n) for n in ('TIMEOUT','BACKEND_ERROR'))
        assert set(dev['by_kind'])==set('arc math code cast picture poem riddle'.split())
        assert all(v['count']==56 and not v['empty'] for v in dev['by_kind'].values())
        score=sum(v['final_correct']*(15 if k in ('cast','code') else 10) for k,v in dev['by_kind'].items())/28
        assert abs(score-cfg['score'])<1e-7 and abs(score-summary['final_points'])<1e-7
        assert game['ports_closed'] and game['health'] and game['cards']==48 and game['cast_submitted']==6
        assert not any(game[n] for n in ('timeouts','illegal','paid','other_protocol_errors','no_buzz'))
        assert e['connected']==e['sealed']==6 and e['model_begin']==e['model_end'] and e['decision']==e['submissions_with_decision']
        if run.get('profile'):
            profile=get('evidence/shared_profile.json')
            assert profile==run['profile'] and profile['nominal_budget_mib']==16384 and profile['context']==8192
            assert profile['max_batch_tokens']==4096 and profile['max_sequences']==4
            assert dev['metadata']['peak_observed_gpu_mib']*1048576<profile['quota_bytes']
        return dict(name=cfg['name'],score=round(score,4),weight=game['weights'],model_files_checked=bool(weights),
            entries=len(names),model_calls=e['model_begin'],actions=e['decision'],cards=game['cards'],profile=run.get('profile'))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run Python without optimization')
    print(json.dumps(audit(*sys.argv[1:]),indent=2))
