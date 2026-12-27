"""Verify the runtime mirror, keeping heavyweight and source datasets off the workstation export."""
from pathlib import Path
import tarfile,json,hashlib,zipfile,sys,re
ROOT=Path(__file__).resolve().parent
proj=ROOT.parents[1]
def sha(b):return hashlib.sha256(b).hexdigest()
def pack(name,manifest_sha,archive_sha,evidence):
    assert re.fullmatch('[a-z0-9_]+',name)
    src=ROOT/(name+'_runtime.tgz')
    assert sha(src.read_bytes())==archive_sha
    runtime={}
    with tarfile.open(src,'r:gz') as t:
        for info in t:
            assert info.isfile() and info.size<100_000_000
            key=info.name
            assert all(x not in ('..','.') for x in key.split('/')) and re.fullmatch('[a-zA-Z0-9_./-]+',key)
            assert not key.startswith('/') and key not in runtime
            runtime[key]=t.extractfile(info).read()
    assert sha(runtime['manifest.sha256'])==manifest_sha
    rows=[r.split('  ',1) for r in runtime['manifest.sha256'].decode().splitlines()]
    manifest={n:h for h,n in rows}
    assert len(manifest)==len(rows)
    assert set(runtime)-{'manifest.sha256'}==set(manifest)-{'model/model.safetensors'}
    for f,d in runtime.items():
        if f!='manifest.sha256':assert sha(d)==manifest[f]
        if f.endswith('.py'):compile(d,f,'exec')
    meta=json.loads(runtime['candidate.json'])
    assert manifest['model/model.safetensors']==meta['weights_sha256']
    exp=json.loads((ROOT/evidence).read_text('utf8'))[name]
    summary=exp['dev28/dev_v41_summary.json']
    assert len(set(summary['unique_ids']))==448 and summary['final_points']==meta['score']
    assert summary['calib_requests']==summary['locked_holdout_requests']==summary['http_400_count']==0
    assert exp['exit'].startswith('done 0')
    target=proj/f'LMFS_V6_{name}_runtime_evidence.zip'
    if target.exists():raise FileExistsError(target)
    note='''# LMFS V6 内部阶段包

这是运行代码、分词器、配置、评测记录和权重指纹的本地副本。约 8.5 GiB 的权重只存放在 L40，未随 ZIP 传输。这里不含题库、训练集、私有服务凭据或运行时参考库。

完整候选路径为 /sata/public/zhw/lmfs-v6/candidate_v6_'''+name+'''/。原启动方式仅适用于已分配的 L40 0 卡和项目已有的上级环境。进入完整目录后运行 sha256sum -c manifest.sha256 核对，再使用 bash start.sh 启动。服务默认只接受本机连接。不要在 Windows 或其他设备上运行这个绑定卡型的入口。

当前成绩为本地 Dev 28 七科加权 '''+f'{meta["score"]:.2f}'+'''/160。'''+('本版包含《诗经》全集的参数记忆训练，诗经题反映已见原文上的闭卷召回，不是未见诗篇的泛化验证。' if name.startswith('p305') else '本版保留原篇目隔离。')+'''尚未确认正式比赛晋级。以项目内最新验收记录为准。

模型 SHA‑256 为 '''+meta['weights_sha256']+'，完整清单 SHA‑256 为 '+manifest_sha+'。'
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for k,d in runtime.items():z.writestr('runtime/'+k,d)
        z.writestr('README.md',note)
        z.writestr('evidence/dev28.json',json.dumps(exp,ensure_ascii=False,indent=2))
        for filename in ['V6_PLAN.md','V6_TIMING.md','V6_PROGRESS.md']:
            z.write(proj/filename,filename)
        z.write(ROOT/'DATA_SOURCES.md','evidence/DATA_SOURCES.md')
        if name.startswith('p305'):
            z.write(ROOT/'pools/p305/manifest.json','evidence/public305_coverage.json')
        if name.startswith('p305t'):
            z.write(ROOT/'pools/p305t/manifest.json','evidence/public305_title_training.json')
        for f in sorted(ROOT.glob('curve_*.json')):
            curves=json.loads(f.read_text('utf8'))
            if name in curves.get('runs',{}):
                z.writestr('evidence/'+f.name,json.dumps(dict(scope=curves['scope'],runs={name:curves['runs'][name]}),indent=2))
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for k,b in runtime.items():assert b==z.read('runtime/'+k)
        print(target,target.stat().st_size,len(z.namelist()),'entries',sha(target.read_bytes()))
if __name__=='__main__':pack(*sys.argv[1:])
