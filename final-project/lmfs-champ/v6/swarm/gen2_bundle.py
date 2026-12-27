"""Prepare only the 28 authorized banks and exact frozen evaluation implementations for local-bank comparison."""
from pathlib import Path
from hashlib import sha256
import json,zipfile,tarfile
D=Path(__file__).resolve().parent
champ=D.parents[1]
root=champ.parent
def h(b):return sha256(b).hexdigest()
def build(path):
    m=champ/'contracts/split_manifest.json'
    s=json.loads(m.read_text('utf8'))
    assert h(m.read_bytes())=='166a7f93067eeb0ea26083f75edfd08020ca42cde0a1a1ed11551153ba275d2d'
    split=s['splits'];dev=split['dev']
    assert len(set(dev))==len(dev)==28 and not (set(dev)&set(split['calib']+split['locked_holdout']))
    if path.exists():raise FileExistsError(path)
    with tarfile.open(champ/'v5/scripts.tgz') as z:
        ev=z.extractfile('eval/eval_dev.py').read()
    assert h(ev)=='1ec444a3f8036b9aec66e655cb39a9c699efc7a702c52cca75f43aecc5949d3f'
    with zipfile.ZipFile(root/'LMFS_V6_p305t_title_runtime_evidence.zip') as z:
        assert h(z.read('runtime/manifest.sha256'))=='7fcc0544101811d18a45633bab324b0c81acf65f5e5d6a59174fba5c7ad8bafe'
        files={k.removeprefix('runtime/'):z.read(k) for k in z.namelist() if k.startswith(('runtime/harness/','runtime/serving/','runtime/contracts/'))}
    with tarfile.open(champ/'v6/policy08.tgz') as z:
        files['evaluate_v6.py']=z.extractfile('evaluate_v6.py').read()
    files['eval/eval_dev.py']=ev
    for name in ('contracts/build_split_manifest.py','contracts/split_manifest.json'):
        files[name]=(champ/name).read_bytes()
    launcher=(champ/'serving/launch_vllm.py').read_bytes()
    assert h(launcher)=='688c086ca519b5073808282239788bfce43812458581310f47ce35076467d56a'
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for i in dev:
            f=root/'final-bench/full/benchmark/banks'/i/'cards.json'
            data=f.read_bytes()
            assert h(data)==s['bank_sha256'][i] and len(json.loads(data))==16
            z.writestr('dev/'+i+'/cards.json',data)
        for idx in ('4','5'):
            for name,data in files.items():
                if name=='serving/launch_vllm.py':
                    data=launcher
                    if idx=='5':
                        assert data.count(b'"4"')==2
                        data=data.replace(b'"4"',b'"5"').replace(b'GPU 4',b'GPU 5')
                z.writestr('slot'+idx+'/'+name,data)
    print(path.name,h(path.read_bytes()),path.stat().st_size)
if __name__=='__main__':build(D/'gen2_dev_only.zip')
