"""Verify the measured runtime snapshots and bundle aggregate evidence without task sources."""
import hashlib,json,zipfile,sys,io,re
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parents[1]
def digest(b):return hashlib.sha256(b).hexdigest()
def read(rel):return json.loads((D/rel).read_text('utf8'))
def build():
    result=R/'LMFS_V6_qualification.zip'
    assert not result.exists()
    docs=['V6_DELIVERY.md','V6_TIMING.md','V6_PROGRESS.md','V6_PLAN.md']
    datasets=['live_p305t_title.json','audit_title.json','buzz_breakdown.json','audit_specialties.json',
        'd3_verified.json','phase_repeats.json','phase_route305.json','phase_title.json','phase_title_raw.json',
        'pair_training.json','dpo_vs_sft.json','code_reuse_pair.json','title_vs_anchor.json','relation_coverage.json',
        'streams1.json','streams2.json','timing6.json','curve_1.json','curve_2.json','curve_3.json',
        'pools/p305/manifest.json','pools/p305/coverage.json','pools/p305t/manifest.json',
        'evidence/p305t_title/confirmation_scores.json','evidence/obj_title_complete/paired.json',
        'evidence/obj_title_complete/summary.json','DATA_SOURCES.md','bench_local.py','deadline_curve.py',
        'profile_tokens.py','replay_clock.py','replay_audit.py','check_clock.py','specialties.py','d3_verify.py',
        'engine/harness/code_codet.py','engine/test_combined.py']
    datasets += [f.name for f in D.glob('phase_*.json')]+['bases.json']
    runs={}
    for p in (D/'bases.json',*sorted(D.glob('phase_*.json'))):
        for k,v in json.loads(p.read_text('utf8')).items():
            s=v.get('summary') or v.get('dev28/dev_v41_summary.json')
            if not s:continue
            assert s['snapshot']=='local_bank_sha256' and s['total']==448 and s['independent_total']==392
            assert s['calib_requests']==s['locked_holdout_requests']==0
            assert len(set(s['unique_ids']))==448
            items={a:q['final_correct'] for a,q in s['by_kind'].items() if a!='object'}
            score=sum((15 if a in ('cast','code') else 10)*n for a,n in items.items())/28
            assert abs(score-s['final_points'])<1e-8
            runs[k]=(score,items)
    assert runs['p305t_title'][0]==101.25 and runs['p305t_title_rep'][1]['poem']==53
    content={f:(R/f).read_bytes() for f in docs}
    for f in sorted(set(datasets)):
        b=(D/f).read_bytes()
        if f.endswith('.json'):json.loads(b)
        content['lmfs-champ/v6/'+f]=b
    for tag in ('p305t_title','p2_choice_rep','p2_multi'):
        path=R/f'LMFS_V6_{tag}_runtime_evidence.zip'
        with zipfile.ZipFile(path) as z:
            assert z.testzip() is None
            meta=json.loads(z.read('runtime/candidate.json'))
            assert meta['name']=='candidate_v6_'+tag and abs(runs[tag][0]-meta['score'])<1e-8
            hashes={path:checksum for checksum,path in (line.split('  ',1) for line in z.read('runtime/manifest.sha256').decode().splitlines())}
            assert hashes['model/model.safetensors']==meta['weights_sha256']
            assert all(digest(z.read('runtime/'+k))==h for k,h in hashes.items() if k!='model/model.safetensors')
        content[path.name]=path.read_bytes()
        assert digest(content[path.name]) in content['V6_DELIVERY.md'].decode()
    for f in ['live_p305t_title.json','audit_title.json']:
        a=read(f)
        t=a['result']
        assert t['health'] and t['ports_closed'] and t['cards']==48 and t['cast_submitted']==6
        assert t['weights']=='5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3'
        assert a['verified_files']==33 and a['exit'].startswith('done 0 ')
        assert not any(t[k] for k in ('illegal','paid','no_buzz','timeouts','other_protocol_errors'))
        assert len(a['bench']['cases'])==10 and sum(x['timed_batches'] for x in a['bench']['cases'])==40
    assert read('audit_title.json')['result']['actions']['stale']=={'buzz':48}
    x=read('evidence/obj_title_complete/summary.json')
    assert x['total_games']==x['valid_games']==192 and not x['scoring_errors'] and not x['leakage_errors']
    assert read('evidence/p305t_title/confirmation_scores.json')['scores']['p305t_title']['n']==60
    trials=read('d3_verified.json')['trials']
    assert len(trials)==2 and all(t['gate_pass'] and not t['timeouts'] and not t['errors'] for t in trials)
    assert all(not f.endswith(('.png','.jpg','.safetensors','.jsonl')) for f in content)
    content['README.md']=('''# LMFS V6 内部验收记录

先读 [交付说明](V6_DELIVERY.md) 和 [时间预算](V6_TIMING.md)。主选、按篇隔离候选及对照的运行代码分别保存在三个 ZIP 中。每份内部 ZIP 反映当时的阶段状态，以外层记录为准。模型权重与实际启动环境留在 L40，未包含在本地证据包。实验代码依赖工作区中的评测框架，不能单独启动。未附加题库、原始对局、训练素材或私有密钥。

共核验 '''+str(len(runs))+''' 份完整七科记录。选模限于同一本地开发版本。未进行正式目标卡实测和盲测。外层 SHA256SUMS 用于文件核验。
''').encode()
    content['SHA256SUMS']=''.join(digest(content[k])+'  '+k+'\n' for k in sorted(content)).encode()
    with zipfile.ZipFile(result,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for k,b in sorted(content.items()):z.writestr(k,b)
    with zipfile.ZipFile(result) as z:
        assert z.testzip() is None and set(z.namelist())==set(content)
        for line in z.read('SHA256SUMS').decode().splitlines():
            h,k=line.split('  ',1)
            assert digest(z.read(k))==h
    print(result,len(runs),len(content),result.stat().st_size,digest(result.read_bytes()))
if __name__=='__main__':build()
