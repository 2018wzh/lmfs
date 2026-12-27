import psutil,time,os
root=psutil.Process(os.getppid())
while True:
 for p in root.children(recursive=True):
  try:
   for s in p.net_connections(kind='tcp'):
    if s.status=='ESTABLISHED' or s.status=='LISTEN':
     print(time.time(),p.pid,s.status,s.laddr.ip,s.laddr.port,s.raddr.ip if s.raddr else '-')
  except psutil.NoSuchProcess:pass
 time.sleep(.2)
