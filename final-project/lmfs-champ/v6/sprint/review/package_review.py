"""Make a portable text-only audit and verify workspace references and included hashes."""
from pathlib import Path
import csv, io, json, re, zipfile, hashlib, subprocess, tempfile, sys
from build_review import D,check,write,q,live,profiles,runs,title
W=D.parents[3]
def pkg():
    assert __debug__
    write()
    md=[W/'V7_AUDIT.md',*sorted(D.glob('*.md')),*sorted((D/'by_kind').glob('*.md'))]
    base=[D/s for s in ('dev.json','practice.json','summary.json','dev_audit.py','practice_audit.py','build_review.py','decisions.csv','matches.csv')]
    base+=[D.parent/s for s in ('gen2_matrix_6.json','paired_policy.json','phase_scores_final.json','sprint_best_trace.json','sprint_mb4_trace.json','sprint_best_profile.json','sprint_mb4_profile.json','object_summary.json','timing_gen_6.json','token_lengths_5.json')]
    files={f.relative_to(W).as_posix():f.read_bytes() for f in base}
    covered=set(md+base)
    checked=[]
    for f in md:
        def local(m):
            label,href=m.groups()
            if href.startswith('https://'):return m.group()
            path=href.split('#')[0]
            source=(f.parent/path).resolve()
            assert source.is_relative_to(W) and source.is_file(),(f.name,path)
            checked.append(href)
            if source in covered:return m.group()
            return label+'（工作区 `'+source.relative_to(W).as_posix()+'`）'
        content=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',local,f.read_text('utf8'))
        files[f.relative_to(W).as_posix()]=content.encode()
    files['README.md']='''# V7 决策审计

从[总报告](V7_AUDIT.md)阅读，或直接打开[逐题表](lmfs-champ/v6/sprint/review/decisions.csv)与[练习回合表](lmfs-champ/v6/sprint/review/matches.csv)。两份表都采用带 BOM 的 UTF-8。八个题型的四轮逐题解释放在 lmfs-champ/v6/sprint/review/by_kind 下。

文字形式的工作区路径指向原项目；此包仅带本次脱敏报告、必要汇总和核对脚本。没有训练材料、模型权重、逐题原始返回、题面、参考答案或请求密钥。单题只提供可观察到的行为记录，未补写隐藏推理。

在解压副本中用 Python 3.11+ 执行 python -B lmfs-champ/v6/sprint/review/build_review.py 可依据脱敏输入复核 448 题、1,792 行以及两版 96 张练习卡。两个 audit 脚本是源端取证逻辑，离线复查无需运行。
'''.encode()
    for tag in title:
        text=(D/'by_kind'/(tag+'.md')).read_text('utf8')
        assert re.findall(r'^## (bank-\d+-\d+)$',text,re.M)==[i for i,e in q.items() if e['kind']==tag]
    for n,num,cols in [('decisions.csv',1792,22),('matches.csv',96,6)]:
        rows=list(csv.reader(io.StringIO((D/n).read_text('utf-8-sig'))))
        assert len(rows)==num+1 and all(len(r)==cols for r in rows)
        assert len(set((r[0],r[2])for r in rows[1:]))==num
    for n,b in files.items():
        if n.endswith('.py'):compile(b,n,'exec')
        if n.endswith('.json'):json.loads(b)
        assert Path(n).suffix in ['.md','.py','.json','.csv']
    files['SHA256SUMS']=''.join(hashlib.sha256(b).hexdigest()+'  '+n+'\n'for n,b in sorted(files.items())).encode()
    with tempfile.TemporaryDirectory() as folder:
        p=Path(folder);a=p/'evidence.zip'
        with zipfile.ZipFile(a,'w',compression=zipfile.ZIP_DEFLATED)as z:
            for n,b in sorted(files.items()):z.writestr(n,b)
        with zipfile.ZipFile(a)as z:
            assert z.testzip() is None
            z.extractall(p)
        r=subprocess.run([sys.executable,'-B','-X','utf8',str(p/D.relative_to(W)/'build_review.py')],cwd=p,capture_output=True,check=True)
        mismatches=[n for n,b in files.items() if (p/n).read_bytes()!=b]
        assert not mismatches,mismatches
        out=W/'LMFS_V7_decision_audit.zip'
        with out.open('xb') as z:z.write(a.read_bytes())
        print(r.stdout.decode().strip(),len(checked),'links',len(files),'files',out.stat().st_size,hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':pkg()
