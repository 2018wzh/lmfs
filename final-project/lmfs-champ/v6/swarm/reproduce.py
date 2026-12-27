"""Run all CPU-only negative controls against the exact signed-off Python sources."""
import json, hashlib, os, subprocess, sys, tempfile, zipfile
from pathlib import Path
D = Path(__file__).resolve().parent
source = D.parents[2]/'LMFS_V6_p305t_title_runtime_evidence.zip'
def release_sources(folder):
    assert hashlib.sha256(source.read_bytes()).hexdigest()=='24692d3ae06838b15e01e3d79a911be5d14c98a19ed65393b8536babb30aa0cb'
    with zipfile.ZipFile(source) as z:
        manifest=z.read('runtime/manifest.sha256')
        assert hashlib.sha256(manifest).hexdigest()=='7fcc0544101811d18a45633bab324b0c81acf65f5e5d6a59174fba5c7ad8bafe'
        for ln in manifest.decode().splitlines():
            digest,name=ln.split('  ',1)
            if name=='model/model.safetensors':continue
            data=z.read('runtime/'+name)
            assert hashlib.sha256(data).hexdigest()==digest
            dst=folder/name
            assert dst.resolve().is_relative_to(folder.resolve())
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(data)
def main():
    output={}
    with tempfile.TemporaryDirectory(prefix='v6-probes-') as tmp:
        root=Path(tmp)
        release_sources(root)
        env=dict(os.environ,PYTHONPATH=str(root),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
        for f in sorted(D.glob('probe_*.py')):
            r=subprocess.run([sys.executable,'-B','-X','utf8',str(f)],cwd=D,env=env,capture_output=True,encoding='utf8',timeout=60)
            if r.returncode:raise RuntimeError(f.name+' '+r.stderr[-650:])
            output[f.stem]=json.loads(r.stdout)
            print(f.stem,'OK')
    assert len(output)==9
    (D/'probes_summary.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
if __name__=='__main__':main()
