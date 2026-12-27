"""Generate a guarded, local-only rehearsal from pinned templates. No external registration."""
from pathlib import Path
import hashlib,sys,json
Z=Path(__file__).resolve().parent
def read(p,h):
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    return b.decode().replace('\r\n','\n')
def make():
    src=read(Z.parent/'v71/prepare_live.py','1827036c4a514686a798e4813204a584dfe43031acc6c1871481e7bfd6b770bb')
    src=src.replace('from worker import HOUSE',"""sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'v71'))
from worker import HOUSE""")
    src=src.replace('    assert not LOCAL and gpu in (4,5)', '''    import datetime
    t=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8)))
    assert __debug__ and t<datetime.datetime(2026,12,25,20,0,tzinfo=t.tzinfo)
    assert not (HOUSE/'stop').exists() and not (HOUSE/'final7/stop').exists()
    assert sha(HOUSE/'v71/worker.py')=='4685a8c45faa8c274b78d9ea33a12e5186dbdaf5ceac4bd844d944527a2605e9'
    assert sha(w/'replay_audit.py')=='9414fc69b3461e8c2cb6ee5c821e2939fed30399b8a5f87c9f965ef0cc031690'
    assert not LOCAL and gpu in (4,5)''')
    src=src.replace("    assert r['summary']['total']==448", """    assert r['recipe']['slot']==gpu and r['recipe']['uuid']==UUIDS[gpu]
    assert r['recipe']['active_limit']==4 and r['recipe']['questions_in_flight']==2
    assert r['summary']['snapshot']=='local_bank_sha256'and r['summary']['independent_total']==392
    assert sum(x['empty']for x in r['by_kind'].values())==0
    assert r['metadata']['peak_observed_gpu_mib']*1048576<20_000_000_000
    assert r['summary']['total']==448""")
    src=src.replace("    (root/'model').symlink_to(source.resolve())",'''    assert shutil.disk_usage(w).free>35*2**30
    expected_files={'chat_template.jinja','config.json','generation_config.json','model.safetensors','processor_config.json','tokenizer.json','tokenizer_config.json'}
    assert {p.name for p in source.iterdir()if p.is_file()}==expected_files
    (root/'model').mkdir()
    for name_model in sorted(expected_files):
        f=source/name_model
        assert f.is_file() and f.resolve().is_relative_to(w)
        shutil.copyfile(f,root/'model'/name_model)
    assert all(not p.is_symlink() for p in root.rglob('*'))''')
    src=src.replace("('V6_','V7_','V71_','LMFS_TRACE')","('V6_','V7_','V71_','V72_','V73_','V74_','V75_','V76_','LMFS_TRACE')")
    src=src.replace("    env.update(CUDA_VISIBLE_DEVICES=str(gpu)", """    env.update(PYTHONPATH=str(root),LMFS_SHARED='1',LMFS_MAX_ACTIVE='4',LMFS_QUOTA_BYTES='20000000000',LMFS_BATCH_TOKENS='4096',
               CUDA_VISIBLE_DEVICES=str(gpu)""")
    assert 'symlink_to'not in src and 'env.update(PYTHONPATH=str(root)'in src and 'assert r[\'recipe\'][\'slot\']==gpu'in src
    a=read(Z.parents[1]/'swarm/accept_trace.py','ef9021c27e0d60e309a0bea172cb8f14b670c8c5d2576b60f3e01035bf4596af')
    p=a.index("            res=h.post('http://127.0.0.1:18084/v1/completions'")
    q=a.index("        with (out/'peer.log')",p)
    a=a[:p]+'''            from contracts import prompt_protocol as pp
            from harness.math_guard import strict_numeric
            prompt=pp.PREFIXES['math']+'\\n2+2=?\\n'+pp.ANSWER_TRIGGER
            res=h.post('http://127.0.0.1:18084/v1/completions',json=dict(model='team-model',prompt=prompt,add_special_tokens=False,temperature=0,max_tokens=32))
            res.raise_for_status()
            choice=res.json()['choices'][0]
            probe=dict(contract_nonempty=bool(choice['text'].strip()),contract_finish=choice['finish_reason'],
                contract_numeric_correct=strict_numeric(choice['text'])=='4',synthetic=True)
            (out/'probe.json').write_text(json.dumps(probe,indent=2))
            assert probe['contract_nonempty'] and probe['contract_numeric_correct'] and choice['finish_reason']=='stop'
'''+a[q:]
    assert a.count("prompt=pp.PREFIXES['math']")==1
    for name,text in [('prep_final.py',src),('accept_final.py',a)]:
        compile(text,name,'exec')
        dest=Z/name
        if not dest.exists():dest.write_bytes(text.encode())
        assert text.encode()==dest.read_bytes()
        print(name,hashlib.sha256(dest.read_bytes()).hexdigest())
if __name__=='__main__':make()
