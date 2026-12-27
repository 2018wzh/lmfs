import concurrent.futures,datetime,json,os,pathlib,subprocess,sys
root=pathlib.Path(__file__).resolve().parents[1]
skill=pathlib.Path.home()/'.agents/skills/ssh-skill/scripts/ssh_execute.py'
def sample(item):
    alias,path=item
    cmd=f'nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits && echo DISK && df -Pk {path}'
    try:
        p=subprocess.run([sys.executable,skill.as_posix(),alias,cmd,'--timeout','30'],capture_output=True,timeout=60,env=dict(os.environ,MSYS_NO_PATHCONV='1',PYTHONUTF8='1'))
        r=json.loads(p.stdout)
        gpu,disk=r['stdout'].split('DISK')
        assert r['success']
        return alias,dict(gpu_csv=gpu.strip().splitlines(),disk_kib=disk.strip().splitlines())
    except Exception as e:
        return alias,dict(error=type(e).__name__)
if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        hosts=dict(pool.map(sample,[('L40-via-wzh110','/sata'),('target5090','/data /tmp'),('RTX3090x2-via-n100','$HOME')]))
    out=root/'status/heartbeat.json'
    tmp=out.with_suffix(f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),gpu_columns='index,name,used_MiB,total_MiB,util_pct',hosts=hosts),indent=2),encoding='utf8')
    tmp.replace(out)
    sys.exit(int(any('error' in h for h in hosts.values())))
