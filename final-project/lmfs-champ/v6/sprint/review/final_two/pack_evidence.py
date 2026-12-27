"""Bundle non-runtime trajectory analysis. Excludes all assessment text, images, reference keys, program bodies and unredacted replies."""
from pathlib import Path
import hashlib,zipfile,json,csv,sys,tempfile,subprocess,re,io
from collections import Counter
D=Path(__file__).resolve().parent
W=D.parents[4]
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    assert __debug__ and (W/'V7_LAST_TWO.md').is_file()
    items=[W/'V7_LAST_TWO.md',*sorted(D.glob('*.md'))]
    items.extend([D/n for n in ['arc_check.py','math_check.py','poem_check.py','picture_check.py','code_check.py','riddle_check.py','cast_check.py','verify_decisions.py','reserve_audit.py','replay35.py','reconcile.py','frozen_runs.py','cross_runs.py','reserve_audit.json','checks.json','provenance.json','trajectory_review.csv','offline_results.json','cross_runs.json','l40_matrix_5_replay.json','gen2_matrix_6_replay.json','gen2_matrix_6_bits.json','l40_matrix_5_bits.json']])
    for n in ['dev.json','practice.json','summary.json','../object_summary.json','../gen2_matrix_6.json','../l40_matrix_5.json','../paired_policy.json']:
        items.append((D.parent/n).resolve())
    files={}; nlinks=0
    for p in items:
        assert p.is_relative_to(W)
        b=p.read_bytes()
        if p.suffix=='.md':
            def fix(m):
                nonlocal nlinks
                label,target=m.groups()
                if target.startswith('http'):return m.group()
                src=(p.parent/target.split('#')[0]).resolve()
                assert src.is_file() and src.is_relative_to(W),(p.name,target)
                nlinks+=1
                if src in items:return m.group()
                return label+'（工作区路径 '+src.relative_to(W).as_posix()+'）'
            b=re.sub(r'\[([^\]]+)\]\(([^)]+)\)',fix,b.decode('utf8')).encode('utf8')
        elif p.suffix=='.py':compile(b,p.name,'exec')
        elif p.suffix=='.json':json.loads(b)
        elif p.suffix=='.csv':
            records=list(csv.DictReader(io.StringIO(b.decode('utf-8-sig'))))
            assert len(records)==392 and len(set(x['匿名题号'] for x in records))==392
            assert Counter(x['科目']for x in records).most_common()==[(k,56)for k in dict.fromkeys(x['科目'] for x in records)]
            assert sum(int(x['35 份历史记录均未得分']) for x in records)==109
            assert sum(int(x['P305T 四组稳定互补']) for x in records)==25
            assert all(not str(v).startswith(('=','@','+','-')) for x in records for v in x.values())
        files[p.relative_to(W).as_posix()]=b
    files['README.md']="""# 两次改进的证据与取舍

先读 [总报告](V7_LAST_TWO.md)。若要查具体题号，打开 [392 题 CSV](lmfs-champ/v6/sprint/review/final_two/trajectory_review.csv) 和 [独立判分补记](lmfs-champ/v6/sprint/review/final_two/judgement.md)。8 份分科和决策报告区分初始判断、证据边界与反例。字段 1/0 表示该条件成立或不成立。P305T 互补指 MB 四轮均未得分且 P305T 四组配对都获分。候选命中只影响诊断，不改变正式结果。所有对照都来自同一批 Dev 题。

在解压副本的 lmfs-champ/v6/sprint/review/final_two 中用 Python 3.11+ 依次执行 python -B cross_runs.py 和 python -B reconcile.py，复算 35 轮互补、策略差异与问题清单。其他脚本仅记录源端取证逻辑，使用原工作区或已移除的临时文件，不属于离线复算前提。原始题目、学生脚本、图像、原始轨迹、参考答案、训练数据、模型和部署包均未附带。不得将题号、统计或得分写入推理与训练。文中的工作区路径只用于审计来源定位。
""".encode()
    files['SHA256SUMS']=''.join(sha(b)+'  '+s+'\n'for s,b in sorted(files.items())).encode()
    with tempfile.TemporaryDirectory()as tmp:
        t=Path(tmp)
        zpath=t/'audit.zip'
        with zipfile.ZipFile(zpath,'x',zipfile.ZIP_DEFLATED)as z:
            for n,b in sorted(files.items()):z.writestr(n,b)
        with zipfile.ZipFile(zpath)as z:
            assert not z.testzip() and len(z.namelist())==len(files)
            z.extractall(t)
        for src in ('cross_runs.py','reconcile.py'):
            subprocess.run([sys.executable,'-B','-X','utf8',src],cwd=t/D.relative_to(W),capture_output=True,check=True)
        failures=[s for s,b in files.items()if b!=(t/s).read_bytes()]
        assert not failures,failures
        dest=W/'LMFS_V7_last_two_audit.zip'
        with dest.open('xb')as out:out.write(zpath.read_bytes())
    print('Verified',len(files),'files',nlinks,'references. Bytes',dest.stat().st_size,sha(dest.read_bytes()))
if __name__=='__main__':main()
