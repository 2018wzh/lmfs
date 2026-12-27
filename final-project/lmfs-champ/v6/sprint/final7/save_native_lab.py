"""Keep the fully autonomous view model as an isolated V8 research snapshot; no arena calls."""
from pathlib import Path
import sys,json,zipfile,hashlib,os,datetime
Z=Path(__file__).resolve().parent;D=Z.parent;W=D.parent
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def run():
    os.umask(0o077);assert __debug__ and D==Path.cwd()==Path('/data/lmfs2026/wzhgjz/final_project/v6_review_1224/sprint7')
    assert sha(Z/'prep_live2.py')=='5ba3e4b50f5bde05364ef49ec699545f82faa9864c2e880e02e714e4498cd4bf'
    text=(Z/'prep_live2.py').read_text()
    start=text.index('    old="5a345e74')
    text=text[:start]+'    return root,evidence\n'
    # The same packaging code, but no rehearsal/eligibility claim on a non-promoted research snapshot.
    env={'__file__':str(Z/'prep_live2.py'),'__name__':'lab_pack'}
    exec(compile(text,'lab_pack','exec'),env)
    root,aux=env['launch_model'](4,'z7nsview_a','v7labfree','','')
    meta=json.loads((root/'candidate.json').read_bytes())
    assert meta['weight_origin']=='z7native' and meta['settings']['V82_VIEW']==meta['settings']['V82_ON']=='1'
    assert 'V82_PICK'not in meta['settings']
    assert meta['weights_sha256']=='373c301182cafd93d467ff5a2d0e6b5d66e7a38beaae2ea478599b9b1e16db84'
    manifest=root/'manifest.sha256'
    pins={p:s for s,p in (s.split('  ',1)for s in manifest.read_text().splitlines())}
    assert not any(p.is_symlink()for p in root.rglob('*'))
    for name,sig in pins.items():assert sha(root/name)==sig
    info=dict(scope='Research only. Free model-driven zoom, not the competition selection. No practice claimed.',
       root=str(root),files=len(pins),weight=meta['weights_sha256'],manifest=sha(manifest))
    archive=Z/'v7labfree.zip'
    with zipfile.ZipFile(archive,'x')as z:
        for name in sorted(list(pins)+['manifest.sha256']):
            if name.startswith('model/'):continue
            assert name.endswith(('.py','.json','.sh','.jinja','.sha256'))
            entry=zipfile.ZipInfo('runtime/'+name,(2026,12,25,0,0,0))
            entry.external_attr=(0o100700 if name.endswith('.sh')else 0o100600)<<16
            z.writestr(entry,(root/name).read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    info['runtime']=sha(archive)
    with (Z/'v7labfree.json').open('x')as f:json.dump(info,f,indent=2)
    print(info,flush=True)
if __name__=='__main__':run()
