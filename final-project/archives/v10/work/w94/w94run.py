import os,subprocess as sp,time,socket,json,urllib.request,pathlib,threading
P=pathlib.Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
def gpu(field,group='compute-apps'):
 return sp.check_output(['nvidia-smi','-i','0','--query-'+group+'='+field,'--format=csv,noheader,nounits'],text=True).strip()
def own():
 total=0
 for line in gpu('pid,used_memory').splitlines():
  pid,mib=line.split(',')
  try:
   if P('/proc/'+pid.strip()).stat().st_uid==os.getuid():total+=int(mib)
  except FileNotFoundError:pass
 return total
def free():
 with socket.socket() as s:
  return s.connect_ex(('127.0.0.1',28635))!=0
peak=0;stop=threading.Event();samples=[]
def monitor():
 global peak
 while not stop.is_set():
  n=own();peak=max(n,peak);samples.append(n)
  stop.wait(.35)
if __name__=='__main__':
 available=int(gpu('memory.free','gpu'))
 print('free MiB',available,'own MiB',own(),'port free',free())
 assert available>=25000 and own()==0 and free()
 t=threading.Thread(target=monitor,daemon=True);t.start()
 client=urllib.request.build_opener(urllib.request.ProxyHandler({}))
 with open('w94/server.log','w') as log:
  proc=sp.Popen(['./start_v10_server.sh'],stdout=log,stderr=sp.STDOUT,env=dict(os.environ,V10_PORT='28635'))
  print('own server',proc.pid)
  try:
   for i in range(240):
    assert proc.poll() is None and t.is_alive() and peak<20000
    try:
     with client.open('http://127.0.0.1:28635/v1/models',timeout=3) as r:
      names=[x['id'] for x in json.load(r)['data']]
      print('models',r.status,names,'peak',peak)
      assert r.status==200 and {P(n).name for n in names}=={'base_mb','pic3','cast-v8'}
      break
    except OSError:time.sleep(1)
   else:raise TimeoutError()
   sp.run(['python','-u','-m','w94smoke'],cwd='runtime_v10',env=dict(os.environ,PYTHONPATH=os.path.abspath('w94')),timeout=180,check=True)
   assert t.is_alive()
  finally:
   if proc.poll() is None:proc.terminate()
   print('server exit',proc.wait(timeout=100))
   for i in range(45):
    if free() and own()==0:break
    time.sleep(1)
   stop.set();t.join()
   print('peak MiB',peak,'samples',len(samples),'own final MiB',own(),'port free',free())
   assert samples and peak<20000 and own()==0 and free()
 print('SMOKE PASS')
