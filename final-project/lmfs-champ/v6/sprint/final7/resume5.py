"""Use the slot-5 launcher pin, with all cross-slot files except that physical guard identical."""
from pathlib import Path
import os,fcntl,json,sys
import paired as p
old=p.checked_inputs
def checked():
    a=old()
    b=json.loads((p.D/'vh71_b/recipe.json').read_bytes())
    assert a['slot']==4 and b['slot']==5
    assert set(a['runtime'])==set(b['runtime'])
    assert [k for k in a['runtime'] if a['runtime'][k]!=b['runtime'][k]]==['serving/launch_vllm.py']
    assert b['runtime']['serving/launch_vllm.py']=='45edfcee0ce775edb9c20d84f4a25bcfa1490863ebdc73d60dc8c265710ecd6f'
    assert p.sha(p.D.parent/'payload/slot5/serving/launch_vllm.py')==b['runtime']['serving/launch_vllm.py']
    for job,model in [('z7mb_b','mb'),('z7ce_b','z7ce')]:
        p.wait_job(job,3)
        r=json.loads((p.D/job/'recipe.json').read_bytes())
        assert r['model']==model
        assert all(r[k]==b[k] for k in ('slot','uuid','seed','runtime','settings','questions_in_flight','active_limit','version','arms'))
    return b
if __name__=='__main__':
    os.umask(0o077)
    os.environ.update(TZ='Asia/Shanghai',CUDA_DEVICE_ORDER='PCI_BUS_ID',SPRINT_SHARED='4',SPRINT_QUESTIONS='2',PYTHONDONTWRITEBYTECODE='1')
    with (p.Z/'paired5.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        p.checked_inputs=checked
        checked()
        p.log('slot 5 reports validated')
        for name in ('z7lang','z7vis'):p.launch(5,name)
        p.log('done')
