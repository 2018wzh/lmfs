"""Package host-verified code without redistributing the multi-gigabyte checkpoint or private summaries."""
from pathlib import Path
import json,zipfile,hashlib,tempfile,shutil,sys,os,subprocess,collections
from portable import package as prepare_a800
Z=Path(__file__).resolve().parent
ROOT=Z.parents[3]
def h(b):return hashlib.sha256(b).hexdigest()
def dump(obj):return (json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
def makezip(dest,files):
    assert not dest.exists()
    files['SHA256SUMS']=''.join(h(b)+'  '+n+'\n'for n,b in sorted(files.items())).encode()
    with zipfile.ZipFile(dest,'x')as z:
        for name,b in sorted(files.items()):
            assert not Path(name).is_absolute()and '..'not in Path(name).parts
            e=zipfile.ZipInfo(name,(2026,12,25,0,0,0));e.create_system=3;e.external_attr=(0o100700 if name.endswith('.sh')else 0o100600)<<16
            z.writestr(e,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=5)
    checkzip(dest)
def checkzip(dest):
    with zipfile.ZipFile(dest)as z:
        assert z.testzip()is None
        sums={n:d for d,n in (s.split('  ',1)for s in z.read('SHA256SUMS').decode().splitlines())}
        assert set(z.namelist())==set(sums)|{'SHA256SUMS'}and len(z.namelist())==len(sums)+1
        for k,v in sums.items():assert h(z.read(k))==v
    print(dest.name,dest.stat().st_size,len(sums),h(dest.read_bytes()),flush=True)
def bundle(trial,final):
    prefix='v7finalnoon'if final else'v7labfree'
    meta=json.loads((Z/(prefix+('_result.json'if final else'.json'))).read_bytes())
    src=Z/(prefix+('_runtime.zip'if final else'.zip'))
    assert h(src.read_bytes())==meta['runtime']
    with zipfile.ZipFile(src)as z:
        assert z.testzip()is None
        files={k:z.read(k)for k in z.namelist()}
    assert h(files['runtime/manifest.sha256'])==meta['manifest']
    cfg=json.loads(files['runtime/candidate.json'])
    provided={name:s for s,name in [r.split('  ',1)for r in files['runtime/manifest.sha256'].decode().splitlines()]}
    # Live rehearsal and lab exporters name the same file digest differently.
    weight=meta['model_hash'] if final else meta['weight']
    assert provided['model/model.safetensors']==weight==cfg['weights_sha256']
    assert len([p for p in provided if p.startswith('model/')])==7
    for key,v in provided.items():
        if not key.startswith('model/'):assert h(files['runtime/'+key])==v
    assert not any(k.startswith('runtime/model/')for k in files)
    if final:
        t=json.loads(files['evidence/trace_summary.json'])
        assert t['match_summary']['health'] and t['match_summary']['ports_closed']
        assert t['events']['model_begin']==t['events']['model_end']
        assert t['events']['connected']==t['events']['sealed']==6
        assert t['match_summary']['cards']==48 and not any(t['same_answer'].values())
        assert json.loads(files['evidence/probe.json'])['contract_numeric_correct']
        assert meta['dev']['candidate_gate']and meta['dev']['retained']==244
        files['evidence/selection.json']=(Z/'selected_noon.json').read_bytes()
        evidence=(Z/'practice_native.json').read_bytes()
        obs=json.loads(evidence)
        assert obs['trial']==prefix and obs['weight']==weight and obs['trace_files']==6
        assert obs['native_enabled'] and obs['model_selects_from_nine']
        files['evidence/practice_native.json']=evidence
    else:
        assert cfg['weight_origin']=='z7native'and cfg['settings']['V82_VIEW']=='1'and 'V82_PICK'not in cfg['settings']
        corrected=Z/'native_probe85_mb_probe85_z7native.json'
        if corrected.exists():files['evidence/synthetic.json']=corrected.read_bytes()
        else:
            data=json.loads((Z/'native_b832_stu83.json').read_bytes())
            for arm in data['paired'].values():
                arm['counts']={k:v for k,v in arm['counts'].items()if not k.endswith('_raw')}
            data['excluded']='Initial raw-completion column excluded due to literal newline escaping.'
            files['evidence/synthetic.json']=dump(data)
        support=json.loads((Z/'native1115.json').read_bytes())
        support['runs']={k:v for k,v in support['runs'].items()if k.startswith('z7ns')}
        files['evidence/native_comparison.json']=dump(support)
        files['evidence/training.json']=dump(json.loads((Z/'models_noon.json').read_bytes())['z7native'])
    files['evidence/host.json']=dump(meta)
    with tempfile.TemporaryDirectory()as td:
        d=Path(td);rt=d/'runtime';dep=d/'deployment'
        for n,b in files.items():
            if n.startswith('runtime/'):
                dst=d/n
                dst.parent.mkdir(parents=True,exist_ok=True)
                dst.write_bytes(b)
        info=prepare_a800(rt,dep)
        for f in dep.iterdir():
            if f.is_file()and f.suffix=='.py':files['deployment/'+f.name]=f.read_bytes()
        assert info['max_images']==(2 if 'V82_ON'in files['runtime/launch.py'].decode() else 1)
        files['evidence/portable_check.json']=dump(info)
        # The repository suite uses synthetic prompts and a CPU sandbox. No GPU or assessment bank.
        p=subprocess.run([sys.executable,'-B','-m','unittest','discover','-s',str(Z.parent/'tests'),'-p','test_*.py'],cwd=d,
          env={**os.environ,'PYTHONPATH':str(rt),'PYTHONDONTWRITEBYTECODE':'1'},capture_output=True,timeout=132)
        if p.returncode:raise RuntimeError(p.stderr.decode('utf8','replace')[-700:])
        assert b'Ran 99 tests' in p.stderr and p.stderr.strip().endswith(b'OK')
        files['evidence/cpu_regression.txt']=p.stderr
    for name,b in files.items():
        if name.endswith('.py'):compile(b,name,'exec')
        if name.endswith('.json'):json.loads(b)
        assert not name.endswith(('.safetensors','.ckpt','.npz','.jsonl','.npy','.bin','.pt','.png','.jpg'))
    view='V82_VIEW'in cfg['settings']
    mode=('按条件发起原生思考，调度器触发取图，模型受约束地选择一个区域。' if 'V82_PICK'in cfg['settings']else
           '模型可以在原生思考中自由请求局部图，也可以跳过。')if view else '本配置采用已通过稳定性复测的原流程，不启用原生思考和学生自主取图。'
    label='V7 唯一封版' if final else 'V7 自主取图实验版，仅供 V8 研究'
    directory=meta.get('model_path')or meta.get('root')
    readme=f"""# {label}

{mode}

推理采用单模型 BF16。此包保留完整运行代码、模型文件清单和核验证据。权重保留在指定 5090 主机，未复制进压缩包。完整模型目录为 \x60{directory}\x60，权重哈希为 \x60{weight}\x60。

在原主机的该目录中使用以下命令。启动器只接受已授权的物理 4 号卡及对应 UUID。开始前确认卡位没有其他作业，默认仅监听本机。该目录应与项目已有的 \x60env\x60 环境处于同一父目录。

```bash
sha256sum -c manifest.sha256
LMFS_L40_SLOT=4 CUDA_VISIBLE_DEVICES=4 bash start.sh
```

实际比赛前按获分配的设备身份适配。deployment 仅包含 A800 共享设备适配和模拟测试，授权字段保持为空，未声称 A800 实机通过。20 GB 配额下使用 16 GiB 执行器、8,192 上下文、4,096 批 token 和峰值四路，低开销版单独保留。

从本包恢复时，按目录名重建 runtime 内容并从同一权重源恢复清单中全部七个 model 文件。先校验运行时 manifest.sha256，再启动。主机以外的文件完整性可用包根目录的 SHA256SUMS 核验。不得把 evidence、教师、训练素材或 Dev 轨迹接入比赛推理。
"""
    files['README.md']=readme.encode()
    dest=ROOT/('LMFS_V7_FINAL_runtime_evidence.zip' if final else 'LMFS_V7_NATIVE_LAB_runtime_evidence.zip')
    if not final and dest.exists():
        assert h(dest.read_bytes())=='3db357677e54aa0001b6bc0e88b16e3fec51413b348fce50d7968b3dd7df5816'
        temp=Z/'lab_completed.zip'
        makezip(temp,files)
        temp.replace(dest)
        checkzip(dest)
    else:makezip(dest,files)
if __name__=='__main__':bundle(None,sys.argv[1]=='final')
