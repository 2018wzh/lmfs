"""Construct a minimal offline handoff and verify it after a cold extraction."""
from pathlib import Path
import json,zipfile,hashlib,os,re,sys,subprocess,tempfile
from pack_noon import Z,ROOT,makezip,checkzip,h
PREFIX=Z.relative_to(ROOT)
PACKS=['LMFS_V7_FINAL_runtime_evidence.zip','LMFS_V7_NATIVE_LAB_runtime_evidence.zip']
PRIMARY='V7_FINAL.md V8_HANDOFF.md V7_FINAL_RUN.md LMFS_V8_REVIEW.html'.split()+PACKS
SHIP=ROOT/'LMFS_V8_HANDOFF.zip'
F=Z/'FROZEN_NOON.json'
FILES="""
FROZEN_NOON.json selected_noon.json v7finalnoon_result.json practice_native.json v7labfree.json
NATIVE_ACCEPTANCE.md TEACHER_TRIALS.md HIDDEN_AND_TEACHER.md BRANCH_STUDY.md
audit_noon.py audit_noon.json release_comparison.json models_noon.json
atlas1.json atlas1.jsonl.gz atlas2.json atlas2.jsonl.gz atlas3.json atlas3.jsonl.gz
roundnoon.json roundnoon_runs.json nativeroundnoon.json
mat72.json mat72.jsonl.gz rankmat.json proofset.json proofset.jsonl.gz rankproof.json
rankhidden.json four_metrics.json student_transfer.json jointstudy.json verifiers.json
native_sets.json native_probe85_mb_probe85_z7native.json mask_z7native.summary.json fine83.summary.json
early_mb.early.json early_vh71.early.json teacher_early.early.json early_p305t.early.json
teacher_stats.json lessons.json pictures_teacher.json pictures_pic_p305t_pic_mb_pic_vh.json
transfer77.json l40_final.json l85_noon.json feature_stats.json h75/features.json grids/manifest.json
case_stats.json aux_stats.json cast_stats.json repair_stats.json curve_stats.json cell_stats.json
grid_normalized.json p_probe2.summary.json
audit_noon.py review_build.py review_browser_test.py review_template.html
rank.py rollup.py ledger.py atlas.py native_roll.py native_trials.py noon_select.py noon_collect.py
live2.py live_evidence.py prep_live2.py accept_final.py entrypoints.py portable.py pack_noon.py handoff_noon.py
arms.py paired.py make_runner.py matrix.py matrix72.json branch_probe.py
study_pool.py prepare_lessons.py newgrids.py teacher_grid.py teacher_aux.py teacher_picture.py
teacher_curve.py teacher_repair.py teacher_tests.py teacher_cell.py teacher_cast.py teacher_early.py
grade_native.py grade_early.py grade_curve.py grade_branch.py grade_teacher.py grade_repair.py
grade_tests.py grade_aux.py grade_cast.py grade_cell.py picture_grade.py aggregate_students.py
native_data.py prepare82b.py train82b.py fit82.sh preserve.py train_layer.py layer_control.py train_retain.py
probe85.py native85/harness/native_gate.py native85/harness/native_turn.py
h75/qengine_export.py make_hidden75.py joint_loss.py train_joint.py test_joint.py
probe75_build.py probe75.py transfer_pictures.py occlusion.py mask_grade.py early_probe.py
test_native.py test_native86.py test_views.py test_matrix.py test_roles.py test_numeric.py test_more_arc.py
""".split()
def read(p):return json.loads(p.read_bytes())
def collect():
    snapshot=read(F)
    assert all(h((Z/name).read_bytes())==digest for name,digest in snapshot["files"].items())
    assert h(F.read_bytes())=='960c6e888c0a9874d2885d8f131bac95229754916052f0ea2620700e8d5f822b'
    rounds=read(Z/'roundnoon_runs.json')
    assert rounds["paired"]["z7ymbpick"]==snapshot["results"]
    aggregate={}
    for n in ('atlas1','atlas2','atlas3'):
        aggregate.update(read(Z/(n+'.json'))['runs'])
    for tag,obs in read(Z/'release_comparison.json').items():
        run=rounds['runs'][tag]
        assert obs['dev_source']==aggregate[tag]['source_sha256'] and obs['cancel_ok']==obs['cancel_tries']==5
        assert not any(obs['summary'][k] for k in ('calib_requests','locked_holdout_requests','http_400_count'))
        assert obs['summary']['final_points']==run['score']
        assert all(y['final_correct']==run['subjects'][k]['correct'] and not y['empty'] for k,y in obs['by_kind'].items())
    for p in PACKS:checkzip(ROOT/p)
    for p,md,model in zip(PACKS,(snapshot['manifest'],snapshot['lab_manifest']),(snapshot['weight'],read(Z/'v7labfree.json')['weight'])):
        with zipfile.ZipFile(ROOT/p) as z:
            assert h(z.read("runtime/manifest.sha256"))==md
            assert json.loads(z.read('runtime/candidate.json'))['weights_sha256']==model
            assert not any(k.startswith('runtime/model/')for k in z.namelist())
            assert b'Ran 99 tests'in z.read('evidence/cpu_regression.txt')
            assert json.loads(z.read("evidence/portable_check.json"))["cpu_tests"]==6
    files={n:(ROOT/n).read_bytes()for n in PRIMARY}
    files.update({(PREFIX/n).as_posix():(Z/n).read_bytes()for n in set(FILES)})
    for n,b in files.items():
        if n.endswith('.json'):json.loads(b)
        if n.endswith('.py'):compile(b,n,'exec')
        assert not n.endswith(('.bin','.safetensors','.jsonl','.npz','.png','.pt','.jpg','.npy','.ckpt'))
        if n.endswith(('.py','.md','.json','.sh','.html')):
            assert not re.search(rb'(?i)(-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----|sk-[A-Za-z0-9_-]{27,}|Authorization:\s*Bearer\s+\S{12,})',b),n
        if n.endswith('.md'):
            for link in re.findall(r'\]\(([^)]+)\)',b.decode('utf8')):
                if link.startswith(('https:','#')):continue
                dest=(Path(n).parent/link).as_posix()
                assert dest in files or (link.endswith('/')and any(o.startswith(dest+'/')for o in files)),(n,link)
    return files
def dry(f):
    with tempfile.TemporaryDirectory() as td:
        rt=Path(td)
        with zipfile.ZipFile(f)as z:
            for p in z.namelist():
                assert not Path(p).is_absolute() and '..' not in Path(p).parts and (rt/p).resolve().is_relative_to(rt)
            z.extractall(rt)
        for p in PACKS:checkzip(rt/p)
        for call in (['audit_noon.py'],['review_build.py','roundnoon','z7ymbpick','review_copy.html','V7封版','atlas1','atlas2','atlas3'],['review_browser_test.py','review_copy.html']):
            r=subprocess.run([sys.executable,'-B','-X','utf8',*call],cwd=rt/PREFIX,capture_output=True,timeout=90)
            if r.returncode:raise RuntimeError(r.stderr.decode('utf8','replace')[-550:])
            print(call[0], 'ok', ''if len(call)==1 else r.stdout.decode('utf8','replace')[-187:],flush=True)
        import gzip,base64
        # gzip headers can carry the construction time. Compare decompressed page data.
        def read_page(p):
            data=p.read_bytes()
            payloads=re.findall(rb'"(H4sI[0-9A-Za-z+/=]{320,})"',data)
            assert len(payloads)==189,len(payloads)
            return (re.sub(rb'"H4sI[0-9A-Za-z+/=]{320,}"',b'""',data),[h(gzip.decompress(base64.b64decode(s))) for s in payloads])
        assert read_page(rt/PREFIX/'review_copy.html')==read_page(rt/'LMFS_V8_REVIEW.html')
        print('Cold extraction: all 189 rendered data blocks and static markup match.',flush=True)
def main():
    assert __debug__
    files=collect()
    if not SHIP.exists():makezip(SHIP,files)
    else:
        checkzip(SHIP)
        with zipfile.ZipFile(SHIP)as z:assert all(z.read(n)==b for n,b in files.items())
    dry(SHIP)
    summary=''.join(h(p.read_bytes())+'  '+p.name+'\n'for p in [SHIP]+[ROOT/name for name in PRIMARY])
    path=ROOT/'LMFS_V7_V8_SHA256SUMS.txt'
    if not path.exists():
        with path.open('x',encoding='utf8',newline='\n')as f:f.write(summary)
    assert path.read_text()==summary
    print(summary,flush=True)
if __name__=='__main__':main()
