"""Reconstruct a separate evidence build, using the existing P305T snapshot, never the working solver tree."""
from pathlib import Path
import difflib,hashlib,json,os,shutil,subprocess,sys,tempfile,zipfile
from reproduce import release_sources, D
PARENT='7fcc0544101811d18a45633bab324b0c81acf65f5e5d6a59174fba5c7ad8bafe'
WEIGHT='5a345e74bd48757a00ee4744506b5aa747b448ab3fca1f9ff129fc0830eb1ab3'
FILES=('harness/object_policy.py','harness/pk_server.py','harness/session.py','harness/trace_log.py','launch.py','serving/backend.py')

def sha(x):return hashlib.sha256(x).hexdigest()

def populate(root):
    release_sources(root)
    diff=[]
    for rel in FILES:
        dest=root/rel
        before=dest.read_text('utf8') if dest.is_file() else ''
        after=(D/'overlay'/rel).read_bytes()
        compile(after,rel,'exec')
        diff.extend(difflib.unified_diff(before.splitlines(keepends=True),after.decode().replace('\r\n','\n').splitlines(keepends=True),fromfile='a/'+rel,tofile='b/'+rel))
        dest.write_bytes(after)
    p=root/'candidate.json'
    meta=json.loads(p.read_text('utf8'))
    assert meta['weights_sha256']==WEIGHT and meta['policy']=='policy08'
    meta.update(name='candidate_v6_p305t_trace2',status='Isolated harness QA. Score inherited from parent Dev run only.',
                parent_manifest=PARENT,trace_schema=1,object_clock='shared_turns_separate_from_seconds')
    p.write_bytes((json.dumps(meta,ensure_ascii=False,indent=2)+'\n').encode())
    manifest={f.relative_to(root).as_posix():sha(f.read_bytes()) for f in root.rglob('*') if f.is_file()}
    manifest['model/model.safetensors']=WEIGHT
    (root/'manifest.sha256').write_bytes(''.join(f'{manifest[k]}  {k}\n' for k in sorted(manifest)).encode())
    return ''.join(diff)

def build():
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        diff=populate(root)
        (D/'harness.diff').write_bytes(diff.encode())
        patch=D/'trace_overlay_v2.zip'
        with zipfile.ZipFile(patch,'w',zipfile.ZIP_DEFLATED) as z:
            for n in (*FILES,'candidate.json','manifest.sha256'):
                z.write(root/n,n)
        with zipfile.ZipFile(patch) as z:
            assert z.testzip() is None
        print(sha(patch.read_bytes()),sha((root/'manifest.sha256').read_bytes()))
if __name__=='__main__':build()
