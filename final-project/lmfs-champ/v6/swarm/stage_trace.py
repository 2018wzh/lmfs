"""CPU-only packaging from two checked manifests. Never edit the scored directory."""
from pathlib import Path
import hashlib,os,shutil,subprocess,tempfile,zipfile,json,sys
W=Path('/sata/public/zhw/lmfs-v6')
parent=W/'candidate_v6_p305t_title'
target=W/'candidate_v6_p305t_trace2'
oldsha='7fcc0544101811d18a45633bab324b0c81acf65f5e5d6a59174fba5c7ad8bafe'
def digest(b):return hashlib.sha256(b).hexdigest()
def fields(b):return {k:h for h,k in [row.split('  ',1) for row in b.decode().splitlines()]}
def stage(zipsha,manifestsha):
    assert __debug__ and not target.exists() and parent.resolve()==parent
    assert os.getenv('CUDA_VISIBLE_DEVICES')==''
    assert shutil.disk_usage(W).free>60*2**30
    old=(parent/'manifest.sha256').read_bytes()
    assert digest(old)==oldsha
    raw=fields(old)
    zpath=W/'trace_overlay_v2.zip'
    assert digest(zpath.read_bytes())==zipsha
    with zipfile.ZipFile(zpath) as z, tempfile.TemporaryDirectory(dir=W,prefix='trace-staging-') as t:
        d=Path(t)/'candidate'
        m=z.read('manifest.sha256')
        assert digest(m)==manifestsha
        new=fields(m)
        assert new.keys()==raw.keys()|{'harness/trace_log.py'}
        assert set(z.namelist())=={'launch.py','candidate.json','manifest.sha256','harness/object_policy.py',
                                   'harness/pk_server.py','harness/session.py','harness/trace_log.py','serving/backend.py'}
        assert new['model/model.safetensors']==raw['model/model.safetensors']
        for name,h in sorted(new.items()):
            p=d/name
            assert p.resolve().is_relative_to(d)
            p.parent.mkdir(exist_ok=True,parents=True)
            if name in z.namelist():
                data=z.read(name)
                assert digest(data)==h
                p.write_bytes(data)
            else:
                assert h==raw[name] and not (parent/name).is_symlink()
                subprocess.run(['cp','--reflink=auto',str(parent/name),str(p)],check=True)
        (d/'manifest.sha256').write_bytes(m)
        (d/'start.sh').chmod(0o700)
        subprocess.run(['sha256sum','-c','manifest.sha256'],cwd=d,check=True)
        subprocess.run(['bash','-n','start.sh'],cwd=d,check=True)
        subprocess.run([str(W/'env/bin/python'),'-B','-c','import launch;from harness import pk_server, trace_log;assert launch.HERE in __import__("pathlib").Path(trace_log.__file__).parents'],cwd=d,check=True)
        assert not target.exists()
        d.rename(target)
        print('verified',len(new),manifestsha,flush=True)

if __name__=='__main__':stage(*sys.argv[1:])
