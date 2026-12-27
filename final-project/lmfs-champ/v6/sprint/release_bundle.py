"""Portable runtime sources and aggregate evidence, with no question, image or weight data."""
from pathlib import Path
import json,hashlib,zipfile,sys
from validate_snapshot import audit
D=Path(__file__).resolve().parent
W=D.parents[2]
def build(label):
    assert label in ('shared','shared_v2','shared_final')
    source=D/('sprint_best_qualified.zip' if label=='shared_final' else 'sprint_mb4_qualified.zip')
    recorded=audit(source)
    assert recorded['profile'] and recorded['weight']=='0e40a57cdb24ae5c5a63fca974e61fd41dbf526c91186f6a72d28309a3e08ef6'
    with zipfile.ZipFile(source) as z:
        files={n:z.read(n) for n in z.namelist()}
    for p in sorted((D/'deployment').iterdir()):
        if p.suffix not in ('.md','.py'):continue
        files['deployment/'+p.name]=p.read_bytes()
    assert b'ASSIGNMENT: Grant | None = None' in files['deployment/a800_policy.py']
    files['validate_snapshot.py']=(D/'validate_snapshot.py').read_bytes()
    for doc in ('V7_SHARED_GPU.md','V7_EXPERIMENTS.md'):
        content=(W/doc).read_text('utf8').replace('(lmfs-champ/v6/sprint/runtime/', '(runtime/')
        files[doc]=content.replace('(lmfs-champ/v6/sprint/deployment/','(deployment/').encode()
    picked=['sprint_mb4_profile.json','sprint_mb4_trace.json','sprint_g2_profile.json','sprint_g2_trace.json','grid_ready.json','teaching_ready.json','teacher_code_stats.json',
            'duel_stats.json','hbm4_summary.json','budget_summary.json','budget_v2_summary.json','budget_v3_summary.json',
            'learner_results.json','transfer_results.json','suite_05.log','short_math/summary.json','timing_p305_1.json',
            'timing_gen_1.json','token_lengths_1.json','fix04_files.json','teaching_pair/qwen4/manifest.json',
            'grid_pair/readable/manifest.json','grid_pair/matrix/manifest.json','gen2_matrix_1.json','l40_matrix_4.json',
            'gen2_matrix_5.json','suite_01.log','suite_02.log','suite_03.log','suite_08.log','suite_09.log',
            'teaching_pair/verify.py','softcast/README.md','object_summary.json']
    picked+=[p.name for p in D.glob('timing_*.json')]+[p.name for p in D.glob('token_lengths_*.json')]
    for t in ['phase_scores.json','paired_policy.json','phase_scores_final.json','gen2_matrix_6.json',
              'l40_matrix_5.json','sprint_best_trace.json','sprint_best_profile.json','qualified_mb.json']:
        if (D/t).is_file():picked.append(t)
    for item in picked:
        f=D/item
        files['lmfs-champ/v6/sprint/'+item]=f.read_bytes()
    for item in ('collect.py','paired_timing.py','phase_scores.py','paired_policy.py','length_audit.py','shared_bench.py','learner_grade.py','sprint_eval.py','protocol_archive.py','suite.py'):
        files['lmfs-champ/v6/sprint/'+item]=(D/item).read_bytes()
    for p in (D/'tests').glob('test_*.py'):files['lmfs-champ/v6/sprint/tests/'+p.name]=p.read_bytes()
    for p in (D/'partial_math').iterdir():
        if p.suffix in ('.py','.patch'):files['lmfs-champ/v6/sprint/partial_math/'+p.name]=p.read_bytes()
    files['README.md']="""# LMFS 共享显存候选 MB
先读 [运行条件和实测](V7_SHARED_GPU.md) 与 [实验记录](V7_EXPERIMENTS.md)。包内 runtime 来自已通过 48 张练习卡的 5090 测试候选。课程提交时仅放入经核准的推理代码、分词器与这一个模型，开发评测脚本、日志和教师均不得并入。测试所用配置在 evidence/shared_profile.json。原目录的启动器只准在原获分配设备运行，测试时另行传入 LMFS_SHARED=1 和 LMFS_MAX_ACTIVE=4，不传环境变量时沿用原来的非共享设置。

本包不含约 8.5 GiB 的学生权重及其配套文件，不含题目、图片、逐题原始返回或连接轨迹。runtime/manifest.sha256 对应服务器上的完整目录。可在包外使用 Python 3.11+ 的校验脚本核验压缩包，提供完整的 model 路径时也会检查全部模型文件。启动需要已装好的 vLLM 0.35.0 及项目依赖。

deployment 是独立且未授权的 A800 启动适配器，仅通过本地模拟。当前不能在 A800 实机启动。此包未外发。实验记录中的工作区链接依赖原有工作区，原始数据不在包内。
""".encode()
    def sha(b):return hashlib.sha256(b).hexdigest()
    for n,x in files.items():
        if n.endswith('.json'):json.loads(x)
        if n.endswith('.py'):compile(x,n,'exec')
    files['SHA256SUMS']=''.join(sha(x)+'  '+n+'\n' for n,x in sorted(files.items())).encode()
    target=W/('LMFS_V7_'+label+'_runtime_evidence.zip')
    assert not target.exists()
    with zipfile.ZipFile(target,'x') as z:
        for n,b in sorted(files.items()):
            item=zipfile.ZipInfo(n,(2026,12,24,20,0,0))
            item.create_system=3
            item.external_attr=(0o100700 if n.endswith('.sh') else 0o100600)<<16
            z.writestr(item,b,compress_type=zipfile.ZIP_DEFLATED)
    print(audit(target))
    print(target.name,sha(target.read_bytes()),target.stat().st_size)
if __name__=='__main__':build(sys.argv[1])
