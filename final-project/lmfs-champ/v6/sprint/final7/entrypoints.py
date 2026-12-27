"""Build only host launch adapters. Never change the harness tested by Dev."""
from pathlib import Path
from hashlib import sha256
import tempfile,subprocess,sys,json,shutil,ast,os
Z=Path(__file__).resolve().parent
def sha(b):return sha256(b).hexdigest()
def probe(text):
    start=text.index("            r = client.post(URL+'/v1/completions'")
    end=text.index('        for port in ports:',start)
    body=r"""            from contracts import prompt_protocol as pp
            from harness.math_guard import strict_numeric
            prompt=pp.PREFIXES['math']+'\n2+2=?\n'+pp.ANSWER_TRIGGER
            r=client.post(URL+'/v1/completions',json=dict(model='team-model',prompt=prompt,
                add_special_tokens=False,temperature=0,max_tokens=32))
            r.raise_for_status()
            response=r.json()['choices'][0]
            if strict_numeric(response['text'])!='4' or response['finish_reason']!='stop':
                raise RuntimeError('Protocol-framed arithmetic probe failed')
            print('probe',True,flush=True)
"""
    result=text[:start]+body+text[end:]
    assert '1 + 1 ='not in result
    compile(result,'launch.py','exec')
    return result
def a800(text,template):
    a=template.index('    for name in tuple(os.environ):')
    b=template.index('    options.update(settings)',a)
    i=text.index('    for name in tuple(os.environ):')
    j=text.index('    options.update(settings)',i)
    out=probe(template[:a]+text[i:j]+template[b:])
    assert '    authorize(args, os.environ)'in out and 'cmd, profile = prepare(args, os.environ, cmd)'in out
    assert 'LMFS_L40_SLOT'not in out
    assert out.count('from a800_policy')==1
    return out
def write(path,data):
    if not path.exists():path.write_bytes(data)
    assert path.read_bytes()==data
def generate():
    src=(Z/'prep_final.py').read_bytes()
    assert sha(src)=='2d7b5e8030c175ca55bc3d5817d3cee8d8804cdcc0dbcd6214dbaed0e6a2f2f8'
    text=src.decode()
    anchor="    compile(launch,'launch.py','exec')"
    assert text.count(anchor)==1
    text=text.replace(anchor,"    from entrypoints import probe\n    launch=probe(launch)\n"+anchor)
    compile(text,'prep_live2.py','exec');write(Z/'prep_live2.py',text.encode())
    old=(Z/'rehearsal.py').read_bytes()
    assert sha(old)=='d09379c92d07ffbac2bef0b63888efbf2b09418717ce21df43c806e10448119a'
    new=old.decode().replace('prep_final.py','prep_live2.py').replace(sha(src),sha(text.encode()))
    new=new.replace("ROOT_PINS={","ROOT_PINS={\n 'sprint7/final7/entrypoints.py':'"+sha(Path(__file__).read_bytes())+"',")
    compile(new,'live2.py','exec')
    target=Z/'live2.py'
    if target.exists() and sha(target.read_bytes())=='1cc321b579ca0a1662ed6849025bda2c8aa97b9e24a749b6f45371e49d478ae5':
        target.write_bytes(new.encode())
    write(target,new.encode())
    print('adapter',sha(text.encode()),'checks',sha(new.encode()))
def tests():
    source=Z.parent/'v71/deployment'
    template=(source/'launch_a800.py').read_text('utf8')
    versions=('anchor73','proof74','roles77','evidence78','resolve80','relations81')
    result={}
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp);dep=d/'deployment';dep.mkdir()
        rt=d/'runtime';rt.mkdir()
        for n in ('a800_policy.py','test_a800.py'):shutil.copyfile(source/n,dep/n)
        shutil.copytree(Z/'anchor73/serving',rt/'serving')
        for name in versions:
            launch=(Z/name/'launch.py').read_text('utf8')
            updated=a800(launch,template)
            (rt/'launch.py').write_bytes(probe(launch).encode())
            (dep/'launch_a800.py').write_bytes(updated.encode())
            p=subprocess.run([sys.executable,'-B','-m','unittest','test_a800'],cwd=dep,capture_output=True,env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1'})
            if p.returncode or b'Ran 6 tests'not in p.stderr or not p.stderr.strip().endswith(b'OK'):raise RuntimeError(p.stderr.decode('utf8','replace')[-540:])
            result[name]=dict(launcher=sha(updated.encode()),tests=p.stderr.decode('utf8','replace').strip().splitlines()[-3:])
        print('CPU only',len(result),result[versions[-1]])
    (Z/'shared_cpu_tests.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':generate();tests()
