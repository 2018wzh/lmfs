"""Package exactly the runtime used in the rehearsal. Separate training code from deployment."""
from pathlib import Path
import hashlib,json,zipfile,tempfile,sys,subprocess
from validate_snapshot import audit
D=Path(__file__).resolve().parent
W=D.parents[3]
def sha(b):return hashlib.sha256(b).hexdigest()
def build():
    a=D/'vh71_live_qualified.zip'
    summary=audit(a)
    with zipfile.ZipFile(a)as z:files={n:z.read(n)for n in z.namelist()}
    model=json.loads(files['runtime/candidate.json'])
    snapshot=json.loads((D/'frozen.json').read_bytes())
    assert summary['weight']==snapshot['weight'] and snapshot['settings']==model['settings']
    assert snapshot['snapshot']==sha((D/'flex71.zip').read_bytes())
    checked=0
    for n,b in files.items():
        if n.startswith(('runtime/harness/','runtime/contracts/','runtime/serving/')) and not n.endswith('launch_vllm.py'):
            assert sha(b)==snapshot['files'][n.removeprefix('runtime/')],n
            checked+=1
    assert checked>=25
    for n in ('inputs_summary.json','hidden_metrics.json','train_summary.json','features.json',
              'export_summary.json','frozen.json','paired.json','observations.json','suite_b.log','test_evidence.json','backup.json'):
        files['evidence/'+n]=(D/n).read_bytes()
    for n in ('build_inputs.py','qengine_export.py','train_hidden.py','hidden_loss.py','test_hidden.py','DESIGN.md'):
        files['training/'+n]=(D/n).read_bytes()
        if n in snapshot:assert sha(files['training/'+n])==snapshot[n]
    for n in ('report71.py','audit71.py','regression.py','test_v71.py','worker.py','prepare_live.py','recheck.py','suite.py','protocol_archive.py'):
        files['verification/'+n]=(D/n).read_bytes()
    for p in (D/'deployment').iterdir():
        if p.suffix in ('.md','.py'):files['deployment/'+p.name]=p.read_bytes()
    assert b'ASSIGNMENT: Grant | None = None'in files['deployment/a800_policy.py']
    files['validate_snapshot.py']=(D/'validate_snapshot.py').read_bytes()
    files['README.md']=(D/'README.md').read_bytes()
    data=json.loads(files['evidence/paired.json'])
    assert data['weight']==summary['weight']
    for tag in ('vh71_a','vh71_b'):
        r=data['runs'][tag]
        assert r['model']=='vh71' and r['settings']==model['settings'] and r['profile']==summary['profile']
        assert not r['primary']['empty'] and not r['http400'] and not any(r['errors'].values())
        assert r['peak_mib']*1048576<20000000000
        assert sum(z['counts'].get('view_ok',0) for z in r['events'].values())>0
    tr=json.loads(files['evidence/train_summary.json'])
    backup=json.loads(files['evidence/backup.json'])
    assert backup['bf16']==summary['weight'] and backup['standalone_model']
    assert files['evidence/probe.json'] and json.loads(files['evidence/probe.json'])['contract_numeric_correct']
    mdl=b''.join(l+b'\n' for l in files['runtime/manifest.sha256'].splitlines() if b'  model/' in l)
    assert sha(mdl)==backup['manifest_sha256'] and len(mdl.splitlines())==backup['files']
    assert tr['hidden_metrics_sha256']==sha(files['evidence/hidden_metrics.json'])
    assert tr['trainer_sha256']==sha(files['training/train_hidden.py'])
    assert tr['loss_code_sha256']==sha(files['training/hidden_loss.py'])
    assert tr['approved']['weight']==data['weight'] and tr['residual']==0
    assert json.loads(files['evidence/observations.json'])['practice']['requests']==summary['model_calls']
    for n,b in files.items():
        if n.endswith('.py'):compile(b,n,'exec')
        if n.endswith('.json'):json.loads(b)
        assert not n.endswith(('.npz','.npy','.gz','.pt','.safetensors','.png','.jpg','.jsonl'))
    files['SHA256SUMS']=''.join(sha(b)+'  '+n+'\n' for n,b in sorted(files.items())).encode()
    with tempfile.TemporaryDirectory()as temp:
        folder=Path(temp)
        dest=folder/'candidate.zip'
        with zipfile.ZipFile(dest,'x')as z:
            for n,b in sorted(files.items()):
                f=zipfile.ZipInfo(n,(2026,12,24,23,45,0))
                f.create_system=3;f.external_attr=(0o100700 if n.endswith('.sh') else 0o100600)<<16
                z.writestr(f,b,compress_type=zipfile.ZIP_DEFLATED)
        print(audit(dest))
        with zipfile.ZipFile(dest)as z:z.extractall(folder)
        subprocess.run([sys.executable,'-B','-X','utf8','validate_snapshot.py',str(dest)],cwd=folder,check=True,stdout=subprocess.DEVNULL)
        subprocess.run([sys.executable,'-B','-X','utf8','-m','unittest','-q','test_a800'],cwd=folder/'deployment',check=True)
        b=dest.read_bytes()
        out=W/'LMFS_V7_1_flex_hidden_runtime_evidence.zip'
        with out.open('xb')as fp:fp.write(b)
    print(out,sha(b),len(b))
if __name__=='__main__':build()
