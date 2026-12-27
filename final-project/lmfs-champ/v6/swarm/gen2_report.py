"""Aggregate the two authorized 5090 runs. Do not export model strings, prompts or reference material."""
from pathlib import Path
import json, subprocess,hashlib,socket
from collections import Counter
R=Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224')
out={}
for name,gpu,port in [('gen2_base',4,18714),('gen2_policy08',5,18715)]:
    d=R/name
    assert (d/'exit').read_text().startswith('0 ')
    summary=json.loads((d/'dev28/dev_v41_summary.json').read_text())
    run=json.loads((d/'dev28/dev_v41_run.json').read_text())
    assert summary['snapshot']=='local_bank_sha256' and summary['total']==448 and len(set(summary['unique_ids']))==448
    assert run['split']=='dev' and run['max_model_len']==8192 and run['concurrency']==4
    assert run['vllm_version']=='0.35.0' and run['dtype']=='bfloat16'
    assert summary['calib_requests']==summary['locked_holdout_requests']==0 and run['calib_requests']==run['locked_holdout_requests']==0
    assert run['prompt_protocol_version']=='0a804d5648cae2dc8429df2682b38631ef6207494ed1f31c8b8a2de7f2362473'
    assert run['use_w7c_guards'] and run['enable_arc_cpu_solver']
    assert len(run['cancel_pressure'])==5 and all(x['cancelled'] and x['generation_token_delta']>0 and x['running_requests_after']==0 for x in run['cancel_pressure'])
    with socket.socket() as sk:
        assert sk.connect_ex(('127.0.0.1',port))!=0
    rows=[r for r in map(json.loads,(d/'dev28/dev_v41_details.jsonl').open()) if r['kind']!='object']
    assert len(rows)==392
    by_kind={k:v for k,v in summary['by_kind'].items() if k!='object'}
    sums={k:v['final_correct'] for k,v in by_kind.items()}
    assert len(sums)==7 and abs(sum(v*(15 if k in ('cast','code') else 10) for k,v in sums.items())/28-summary['final_points'])<1e-6
    out[name]=dict(gpu=gpu,exit=(d/'exit').read_text().strip(),port_closed=True,parent='champion_v3_gen2',
        parent_weight_sha256='75488277eca1221350439ef588647e12b62850965e15fb22bf3c19f23b0fbef1',
        manifest_sha256='385dea4c797d4b8836a53c40ca1faac48a35ce0b647ac5499e6b51a5959e8aaf',
        model=run['model_checkpoint_hash'],version=run['vllm_version'],by_kind=by_kind,correct=sum(sums.values()),
        verified_files=25,snapshot=summary['snapshot'],calib_requests=0,locked_holdout_requests=0,rows=448,primary=392,
        error_tags=summary['error_tag_counts'],fast_points=summary['fast_points'],final_points=summary['final_points'],
        final_p95_ms=summary['final_p95_ms'],empty=summary['output_flags']['final_empty'],error_400=summary['http_400_count'],
        cancellation_checks=len(run['cancel_pressure']),startup_s=run['startup_s'],wall_s=run['total_seconds'])
    print(name,sums,summary['final_points'],summary['output_flags']['final_empty'],summary['error_tag_counts'].get('BACKEND_ERROR',0),summary['error_tag_counts'].get('TIMEOUT',0))
assert len({v['model'] for v in out.values()})==1
(R/'gen2_report.json').write_text(json.dumps(out,indent=2)+'\n')
