"""Stage a single, immutable BF16 candidate; no training items, raw traces or teacher access."""
import os,hashlib,json,shutil,tempfile,time,subprocess,sys,re
from pathlib import Path
W=Path('/sata/public/zhw/lmfs-v6')
V=W.parent/'lmfs-v5'
def read(f):return json.loads(f.read_text())
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def stage(run,episode,mode,version):
    assert all(re.fullmatch(r'[A-Za-z][A-Za-z0-9_]+',t) for t in (run,episode,mode,version))
    exp=W/run
    assert (exp/'exit').read_text().startswith('done 0 ') and 'route' not in run
    root={'ref_b4':V/'b4_run/e2','ref_a3':V/'arc_only'}.get(episode,W/episode)
    model=(root/'merged').resolve()
    merge=read(root/'merge.json')
    assert merge['comparison']['argmax_rate']==1.0 and not merge['residual_lora']
    assert model.parent.is_relative_to(W) or episode in ('ref_b4','ref_a3')
    summary=read(exp/'dev28/dev_v41_summary.json')
    info=read(exp/'dev28/dev_v41_run.json')
    assert info['model_checkpoint_hash']==merge['merged']['sha256']
    assert info['split']=='dev' and summary['snapshot']=='local_bank_sha256' and len(set(summary['unique_ids']))==448
    assert summary['calib_requests']==summary['locked_holdout_requests']==summary['http_400_count']==0
    assert not summary['error_tag_counts'].get('BACKEND_ERROR',0) and not summary['error_tag_counts'].get('TIMEOUT',0)
    assert summary['by_kind']['poem']['final_correct']>=30 and summary['by_kind']['code']['final_correct']>=42
    assert summary['final_p95_ms']<8000
    assert mode in ('anchor','forward','title') and version in ('policy04','policy05','policy06','policy07','policy08','policy09','policy10','policy11','policy12')
    assert mode!='title' or version in ('policy08','policy12')
    code=W/version/'slot0'
    assert (code/'verified').exists()
    # An exact match of experimental recipe and checkpoint is required.
    exp_version,exp_model,exp_mode=(exp/'policy').read_text().split()
    assert exp_model==episode and exp_mode==mode and exp_version==version
    env={}
    for line in (exp/'settings.txt').read_text().splitlines():
        k,v=line.split('=',1)
        assert k in ('V6_MATH_SINGLE','V6_CAST_DEBIAS','V6_ARC_RULES','V6_BALANCED_CAST','V6_POEM_WIDTH','V6_VERSE_MODE','V6_POEM_REVERSE','V6_POEM_EARLY','V6_CODE_TESTS','V6_MATH_VIEWS','V6_NUMERIC_VOTE','V6_REUSE_C0') and re.fullmatch('[a-zA-Z0-9_]+',v)
        env[k]=v
    assert env['V6_VERSE_MODE']==mode
    name='candidate_v6_'+run
    dest=W/name
    assert not dest.exists()
    assert shutil.disk_usage(W).free>=40*2**30
    with tempfile.TemporaryDirectory(dir=W,prefix='stage-v6-') as temp:
        p=Path(temp)/name
        d=p/'model';d.mkdir(parents=True)
        for f,h in merge['merged']['files'].items():
            assert Path(f).name==f and not f.startswith('adapter') and (model/f).is_file()
            subprocess.run(['cp','--reflink=auto',str(model/f),str(d/f)],check=True)
            assert sha(d/f)==h
        shutil.copy2(V/'base/LICENSE',d/'LICENSE')
        for ns in ('contracts','harness','serving'):
            (p/ns).mkdir()
            for f in sorted((code/ns).iterdir()):
                if ns=='contracts' and f.name!='prompt_protocol.py':continue
                if f.suffix=='.py' or f.name=='raw_image_template.jinja':
                    shutil.copyfile(f,p/ns/f.name)
        text=(V/'candidate_v5_B4E2/launch.py').read_text()
        assert 'def main():' in text and '--model' in text
        text=text.replace("    os.chdir(HERE)",'''    os.chdir(HERE)
    for name in tuple(os.environ):
        if name.startswith("V6_"):
            del os.environ[name]
    options = __RECORDED_OPTIONS__
    options['V6_POEM_TOKENIZER'] = str(MODEL)
    os.environ.update(options)
    device=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
    if device!='GPU-7680f438-f96d-00f7-766d-b0787597d204':
        raise RuntimeError("Unassigned GPU")'''.replace('__RECORDED_OPTIONS__',repr(env)))
        assert 'V6_POEM_TOKENIZER' in text and 'Unassigned GPU' in text
        compile(text,'launch.py','exec')
        (p/'launch.py').write_text(text)
        (p/'start.sh').write_text("""#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
exec ../env/bin/python -B -u launch.py
""")
        (p/'start.sh').chmod(0o750)
        subprocess.run(['bash','-n','start.sh'],cwd=p,check=True)
        assert (W/'env/bin/python').exists()
        subprocess.run([str(W/'env/bin/python'),'-B','-c','import launch;from harness import pk_server,solvers;assert launch.MODEL.is_dir() and launch.HERE in __import__("pathlib").Path(solvers.__file__).parents'],cwd=p,check=True)
        metadata=dict(name=name,model='Qwen3.5-4B-Base',status='internal candidate, awaiting qualification',
            origin=episode,policy=version,settings=env,score=summary['final_points'],
            weights_sha256=merge['merged']['files']['model.safetensors'],snapshot=summary['snapshot'],
            prompts_sha256=info['prompt_protocol_version'],temperature=2.394996992501495)
        (p/'candidate.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
        files=[f for f in sorted(p.rglob('*')) if f.is_file()]
        assert not any(f.suffix in {'.jsonl','.png','.jpg','.pkl','.pt'} or f.is_symlink() for f in files)
        (p/'manifest.sha256').write_text(''.join(sha(f)+'  '+f.relative_to(p).as_posix()+'\n' for f in files))
        print('staged',name,sha(p/'manifest.sha256'),len(files),flush=True)
        p.rename(dest)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('verification required')
    stage(*sys.argv[1:])
