"""Download public ModelScope checkpoints in independent HTTP byte ranges."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import time
from urllib.parse import quote
import requests
ROOT=Path('base-models')
CHUNK=64*1024*1024
MODELS=(('Qwen/Qwen3.5-4B-Base','Qwen3.5-4B-Base'),('LLM-Research/gemma-3-4b-pt','gemma-3-4b-pt'))
def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def metadata(repo):
    endpoint='https://modelscope.cn/api/v1/models/'+repo
    response=requests.get(endpoint+'/repo/files',params={'Revision':'master','Recursive':'true'},timeout=60)
    response.raise_for_status()
    return endpoint,response.json()['Data']['Files']
def task(endpoint,item,target):
    size=item['Size']
    path=item['Path']
    url=endpoint+'/repo?Revision=master&FilePath='+quote(path,safe='')
    if target.exists() and target.stat().st_size==size and digest(target)==item['Sha256']:
        print('verified existing',target,flush=True)
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    partial=target.with_name(target.name+'.range')
    state=partial.with_suffix('.completed')
    done=set(map(int,state.read_text().split())) if state.exists() else set()
    fd=os.open(partial,os.O_RDWR|os.O_CREAT,0o600)
    try:
        previous=target.with_name(target.name+'.incomplete')
        if not done and previous.exists():
            with previous.open('rb') as inp:
                for start in range(0,previous.stat().st_size//CHUNK*CHUNK,CHUNK):
                    data=inp.read(CHUNK)
                    if len(data)!=CHUNK:break
                    os.pwrite(fd,data,start)
                    done.add(start)
        os.ftruncate(fd,size)
        starts=range(0,size,CHUNK)
        def fetch(start):
            end=min(start+CHUNK,size)-1
            for attempt in range(8):
                try:
                    with requests.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(20,90)) as r:
                        r.raise_for_status()
                        if r.status_code != 206 and not (start==0 and end==size-1 and r.status_code==200):
                            raise ValueError(f'range status {r.status_code}')
                        pos=start
                        for data in r.iter_content(1024*1024):
                            if pos+len(data)>end+1:raise ValueError('oversized range')
                            os.pwrite(fd,data,pos)
                            pos+=len(data)
                        if pos!=end+1:raise ValueError('incomplete range')
                    return start
                except Exception as exc:
                    print('retry',target.name,start,repr(exc)[:160],flush=True)
                    time.sleep(min(2**attempt,15))
            raise RuntimeError(f'failed to download {path}:{start}')
        with cf.ThreadPoolExecutor(max_workers=10 if size>CHUNK else 1) as pool:
            futures=[pool.submit(fetch,start) for start in starts if start not in done]
            for future in cf.as_completed(futures):
                done.add(future.result())
                state.write_text(' '.join(str(v) for v in sorted(done)))
                if size>CHUNK:print(target.name,len(done),'/',len(starts),'chunks',flush=True)
    finally:
        os.close(fd)
    if digest(partial)!=item['Sha256']:
        raise RuntimeError(f'SHA256 mismatch {target}')
    partial.replace(target)
    state.unlink(missing_ok=True)
    print('verified',target,size,flush=True)
def download(repo,name):
    endpoint,files=metadata(repo)
    files=[x for x in files if x['Type']=='blob' and not x['Path'].startswith('.') and not x['Path'].endswith(('.md','.png','.jpg','.jpeg','.pdf'))]
    print(name,[(v['Path'],v['Size']) for v in files],flush=True)
    (ROOT/name).mkdir(parents=True,exist_ok=True)
    (ROOT/name/'modelscope-manifest.json').write_text(json.dumps(files,indent=2))
    # One large tensor shard at a time, parallel ranged transfers for each shard.
    for item in sorted(files,key=lambda x:x['Size']):
        task(endpoint,item,ROOT/name/item['Path'])
    (ROOT/name/'.download-complete').touch()
for repo,name in MODELS:
    download(repo,name)
