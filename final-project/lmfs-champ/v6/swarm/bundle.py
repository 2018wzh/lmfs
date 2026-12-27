"""Bundle the reviewed harness and aggregated, question-free evidence. Do not include weights or real journals."""
from pathlib import Path
import hashlib,json,re,tempfile,zipfile
from build_trace import D,WEIGHT,populate
ROOT=D.parents[2]
def h(b):return hashlib.sha256(b).hexdigest()
def main():
    files={}
    with tempfile.TemporaryDirectory() as t:
        root=Path(t)
        patch=populate(root)
        assert patch==(D/'harness.diff').read_text('utf8')
        data=(root/'manifest.sha256').read_bytes()
        assert h(data)=='9f39d594b424af8810852b304db4fc45b297b2a8fbfa946101ad4656610ef087'
        entries={p:v for v,p in (row.split('  ',1) for row in data.decode().splitlines())}
        assert len(entries)==34 and entries['model/model.safetensors']==WEIGHT
        for p in root.rglob('*'):
            if not p.is_file():continue
            name=p.relative_to(root).as_posix()
            b=p.read_bytes()
            if name!='manifest.sha256':assert h(b)==entries[name]
            files['runtime/'+name]=b
    artifacts=['V6_SWARM_REVIEW.md','V6_PROGRESS.md','lmfs-champ/v6/score_breakdown.json',
        'lmfs-champ/v6/d3_verified.json','lmfs-champ/v6/audit_specialties.json','lmfs-champ/v6/bases.json',
        'final-project-arena/docs/02_API接口.md','final-project-arena/docs/04_学生实验讲义.md',
        'final-project-arena/docs/06_同步发题与公平性.md']
    artifacts.extend(p.relative_to(ROOT).as_posix() for p in D.parent.glob('phase_*.json'))
    for name in artifacts:
        files[name]=(ROOT/name).read_bytes()
    for path in (D/'overlay').rglob('*.py'):
        rel=path.relative_to(D/'overlay').as_posix()
        assert files['runtime/'+rel]==path.read_bytes()
        files[path.relative_to(ROOT).as_posix()]=path.read_bytes()
    for p in D.iterdir():
        if not p.is_file() or p.name in ('trace_trial.sh',):continue
        if p.suffix in ('.json','.md','.log','.py','.sh','.diff') or p.name=='synthetic_example.jsonl':
            files[p.relative_to(ROOT).as_posix()]=p.read_bytes()
    for name,b in files.items():
        assert not name.endswith(('.safetensors','.png','.jpg','.pt','.tgz','.zip'))
        if name.endswith('.jsonl'):
            assert name.endswith('synthetic_example.jsonl') and json.loads(b.splitlines()[0])['data']['weight']=='synthetic'
        if name.endswith('.json'):json.loads(b)
        if name.endswith('.py'):compile(b,name,'exec')
    for name in ('V6_SWARM_REVIEW.md','lmfs-champ/v6/swarm/README.md'):
        for link in re.findall(r'\]\(([^)]+)\)',files[name].decode()):
            if link.startswith('http'):continue
            rel=(Path(name).parent/link.split('#')[0]).as_posix()
            assert rel in files,rel
    files['README.md']='''# LMFS V6 分科复盘与留档候选

先读 [分科复盘](V6_SWARM_REVIEW.md)，再读 [记录字段、权限和验证](lmfs-champ/v6/swarm/README.md)。runtime 是 P305T 版本的启动代码、分词器与配置，需要 L40 已有的上级环境和经过核验的模型权重。实际完整目录在 L40，压缩包不包含约 8.5 GiB 的模型。runtime/manifest.sha256 记录了完整模型，外层 SHA256SUMS 只校验本包。两套已验收的历史候选未被覆盖。

统计只包含已获准的开发结果。示例文件由模拟响应产生，没有分发模型调用原文、真实对局日志、题库或图片。smoke、复现实验和比对脚本依赖原工作区的起始 ZIP、框架、训练侧日志或远程环境。swarm/overlay 在此包中以实际 runtime 内的同名文件呈现。请勿把评测或复盘目录并入赛场运行目录。
'''.encode()
    files['SHA256SUMS']=''.join(h(b)+'  '+p+'\n' for p,b in sorted(files.items())).encode()
    out=ROOT/'LMFS_V6_swarm_audit.zip'
    with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for name,b in sorted(files.items()):z.writestr(name,b)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
        for line in z.read("SHA256SUMS").decode().splitlines():
            sha,name=line.split('  ',1)
            assert h(z.read(name))==sha
    print(out,len(files),out.stat().st_size,h(out.read_bytes()))
if __name__=='__main__':main()
