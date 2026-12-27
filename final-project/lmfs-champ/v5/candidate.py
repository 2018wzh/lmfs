"""Create an unpromoted offline L40 candidate, separate from data and training assets."""
import hashlib,json,os,shutil,sys,subprocess,tempfile
from pathlib import Path
root=Path.cwd()
assert root.as_posix()=='/sata/public/zhw/lmfs-v5'
tag=sys.argv[1] if len(sys.argv)>1 else 'A3'
branch={'A3':'arc_only','B4E1':'b4_run/e1','B4E2':'b4_run/e2','B5':'b5_run'}[tag]
name='candidate_v5_'+tag
dest=root/name
assert not dest.exists()
source=root/branch
report=source/'report.json' if (source/'report.json').exists() else source.parent/'report.json'
dev=json.load(open(source/'dev28/dev_v41_summary.json'))
assert dev['snapshot']=='local_bank_sha256' and dev['total']==448 and dev['calib_requests']==dev['locked_holdout_requests']==dev['http_400_count']==0
assert json.load(open(report))['loaded_lora_tensors']==400
merge=json.load(open(source/'merge.json'))
assert not merge['residual_lora'] and merge['comparison']['argmax_rate']==1.0
expected=merge['merged']['files']
assert expected['model.safetensors']==('00137dda7a4a5583609b544f8980f95344c3c15f612d9c98aa820f9736b2b1fb' if tag=='A3' else sys.argv[2])
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
with tempfile.TemporaryDirectory(dir=root,prefix='stage-a3-') as temp:
    stage=Path(temp)/name
    model=stage/'model';model.mkdir(parents=True)
    for file,h in expected.items():
        assert Path(file).name==file and not file.startswith('adapter')
        src=source/'merged'/file
        subprocess.run(['cp','--reflink=auto',str(src),str(model/file)],check=True)
        assert sha(model/file)==h
    shutil.copyfile(root/'base/LICENSE',model/'LICENSE')
    for namespace in ['contracts','harness','serving']:
        (stage/namespace).mkdir()
        for f in sorted((root/'live'/namespace).glob('*.py')):
            if namespace=='contracts' and f.name!='prompt_protocol.py': continue
            shutil.copy2(f,stage/namespace/f.name)
    shutil.copy2(root/'live/serving/raw_image_template.jinja',stage/'serving/raw_image_template.jinja')
    text=(root/'live/launch.py').read_text()
    assert "MODEL = ROOT / 'model'" in text
    text=text.replace("MODEL = ROOT / 'model'","MODEL = HERE / 'model'").replace("URL+'/health', 180","URL+'/health', 600")
    text=text.replace("    parser.add_argument('--dev', action='store_true')","    parser.set_defaults(dev=False)")
    text=text.replace("    out = HERE / time.strftime('run-%Y%m%d-%H%M%S')","    out = ROOT / time.strftime('agent-%Y%m%d-%H%M%S')")
    text=text.replace("runner = start('matches', ['rehearse.py',str(out)]) if args.dev else None","runner = None")
    compile(text,'launch.py','exec')
    (stage/'launch.py').write_text(text)
    (stage/'start.sh').write_text("""#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
exec ../env/bin/python -B -u launch.py
""")
    (stage/'start.sh').chmod(0o750)
    subprocess.run(['bash','-n','start.sh'],cwd=stage,check=True)
    subprocess.run([sys.executable,'-B','-c',"from harness import pk_server; import launch; from pathlib import Path; assert launch.MODEL.is_dir() and Path(pk_server.__file__).resolve().is_relative_to(Path.cwd())"],cwd=stage,
                   env=dict(os.environ,PYTHONPATH=str(stage),CUDA_VISIBLE_DEVICES=''),check=True)
    (stage/'candidate.json').write_text(json.dumps(dict(name=name,status='internal candidate, not promoted',base='Qwen3.5-4B-Base',parent='S2' if tag=='A3' else 'A3',weights_sha256=expected['model.safetensors'],scale=merge['adapter_scale'],data_fingerprint=json.load(open(report))['dataset_hash'],snapshot='local_bank_sha256',points=dev['final_points'],T=2.394996992501495),indent=2))
    files=[f for f in sorted(stage.rglob('*')) if f.is_file()]
    assert len(list(model.glob('*.safetensors')))==1 and not any(f.suffix in ('.jsonl','.png','.pt','.pyc') or f.is_symlink() for f in files)
    (stage/'manifest.sha256').write_text(''.join(f'{sha(f)}  {f.relative_to(stage)}\n' for f in files))
    subprocess.run(['sha256sum','-c','manifest.sha256'],cwd=stage,check=True)
    stage.rename(dest)
    print('verified',len(files),sha(dest/'manifest.sha256'))
