"""Assemble a Dev-only test runner from hashed Gen-2 sources plus the reliability patch."""
from pathlib import Path
import hashlib,tarfile,io
here=Path(__file__).resolve().parent
project=here.parent
r=project/'reliability'
with tarfile.open(here/'live.tgz','w:gz') as t:
    def put(name,text):
        b=text.encode()
        f=tarfile.TarInfo('live/'+name)
        f.size=len(b)
        t.addfile(f,io.BytesIO(b))
    for line in (project/'reports/w9_v3_seal/manifest.sha256').read_text().splitlines():
        h,f=line.split()
        if f.split('/')[0] not in ('harness','contracts','serving'):continue
        assert hashlib.sha256((project/f).read_bytes()).hexdigest()==h
        t.add(project/f,arcname='live/'+f)
    t.add(r/'agent.patch',arcname='live/agent.patch')
    t.add(project/'contracts/split_manifest.json',arcname='live/contracts/split_manifest.json')
    launch=(r/'launch.py').read_text(encoding='utf8')
    launch=launch.replace("MODEL = ROOT / 'champion_v3_gen2/model'","MODEL = ROOT / 'model'").replace("CUDA_VISIBLE_DEVICES='4'","CUDA_VISIBLE_DEVICES='0'").replace("'-i', '4'","'-i', '0'").replace('GPU4 busy','GPU0 busy')
    launch=launch.replace("    used, util =",'''    if subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=name','--format=csv,noheader'],text=True).strip() != 'NVIDIA L40':
        raise RuntimeError("Unexpected device")
    used, util =''')
    launch=launch.replace("    model_path", "    model_path")
    put('launch.py',launch)
    put('rehearse.py',(r/'rehearse.py').read_text('utf8').replace("manifest['remote_bank_sha256']","manifest['bank_sha256']"))
    put('cast_controls.py',(project/'reports/w9_v3_seal/run_h1_cast_controls.py').read_text('utf8').replace('ROOT = Path(__file__).resolve().parents[1]','ROOT = Path(__file__).resolve().parents[1]'))
    put('bench_w9_dev28.py',(project/'eval/bench_w9_dev28.py').read_text('utf8').replace('"-i", "4"','"-i", "0"').replace('gpu4_used_mib','gpu0_used_mib').replace('gpu4_mib','gpu0_mib'))
    t.add(project/'eval/bench_r5_probes.py',arcname='live/bench_r5_probes.py')
