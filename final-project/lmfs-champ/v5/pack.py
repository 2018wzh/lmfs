"""Build a separate L40 checkout with explicit device guards."""
import tarfile,io
from pathlib import Path
p=Path(__file__).resolve().parent
src=p.parent
with tarfile.open(p/'scripts.tgz','w:gz') as t:
    for path in ['train/train_lora.py','train/merge_lora.py','serving/launch_vllm.py','eval/eval_dev.py']:
        code=(src/path).read_text(encoding='utf8')
        if path=='eval/eval_dev.py':
            assert 'manifest["remote_bank_sha256"][bank]' in code
            code=code.replace('manifest["remote_bank_sha256"][bank]', 'manifest["bank_sha256"][bank]').replace('summary={"unique_ids":','summary={"snapshot":"local_bank_sha256","unique_ids":')
        code=code.replace("('4,5','4')","('0,1','0','1')")
        if path=='train/merge_lora.py':
            guard="assert os.environ.get('CUDA_VISIBLE_DEVICES')=='4'"
            assert code.count(guard)==1
            code=code.replace(guard,"if os.environ.get('CUDA_VISIBLE_DEVICES')!='0' or 'L40' not in torch.cuda.get_device_name(0): raise RuntimeError('Expected L40 GPU 0')")
        if path.startswith('serving/'):
            code=code.replace('"4"','"0"').replace('GPU 4','L40 GPU 0').replace('gpu_mib() > 4','gpu_mib() > 40').replace('gpu_mib()<=4','gpu_mib()<=40')
        data=code.encode()
        f=tarfile.TarInfo(path); f.size=len(data);t.addfile(f,io.BytesIO(data))
    for path in ['pipeline.sh','check_data.py','recover.sh','expert_stage.sh']:
        t.add(p/path,arcname=path)
