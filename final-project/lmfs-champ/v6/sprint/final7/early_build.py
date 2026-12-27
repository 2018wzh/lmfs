"""Replace the diagram pool and remove the unrelated grid inversion calls. No live use."""
from pathlib import Path
from hashlib import sha256
D=Path(__file__).resolve().parent
s=(D/'branch_probe.py').read_bytes()
assert sha256(s).hexdigest()=='2290525973225ed9a05e63f949ea8a92f5f473f618c6f94a434cc643dd58b0ec'
s=s.decode()
s=s[:s.index('    path=(Z if w.LOCAL')]+'''    path=Z/'early.zip'
    assert w.sha(path)=='57a1b759d8af11a8707ada6db4153f90933564d6e9b5ce9b1932a231a0fa5dae'
    with zipfile.ZipFile(path)as z:
        assert not z.testzip()
        memo={k:z.read(k)for k in z.namelist()}
    q=json.loads(memo['items.json'])
    assert len(memo)==161 and len(q)==len({v['id']for v in q})==160
    assert all(set(v)=={'id','image','prompt'} and sha(memo[v['image']])[:24]==v['id'] for v in q)
'''+s[s.index('    if w.LOCAL:\n        stamp='):]
s=s[:s.index('                task=fact_calc.classify')]+s[s.index('                outputs=await call(requests)'):]
s=s.replace('facts=outputs[-2:],branches=branches','branches=branches').replace('task=task.kind,seconds=seconds','seconds=seconds')
s=s.replace("if __name__=='__main__':asyncio.run(main(int(sys.argv[1]),*sys.argv[2:]))",'''if __name__=='__main__':
    g=int(sys.argv[1])
    assert g in w.UUIDS and now()<datetime.datetime(2026,12,25,16,tzinfo=w.TZ)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(g),CUDA_DEVICE_ORDER="PCI_BUS_ID",OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',VLLM_NO_USAGE_STATS='1',TOKENIZERS_PARALLELISM='false')
    asyncio.run(main(g,*sys.argv[2:]))''')
compile(s,'early_probe.py','exec')
(D/'early_probe.py').write_bytes(s.encode())
print(sha256(s.encode()).hexdigest())
