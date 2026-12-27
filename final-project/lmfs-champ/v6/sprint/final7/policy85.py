from policy84 import runtime
from make_runner import D,build,replace
def recipe():
    f=runtime()
    replace(f,'sprint_eval.py','            argv,profile=from_environment(cmd(*args,**kwargs),total)',
    '''            argv,profile=from_environment(cmd(*args,**kwargs),total)
            i=argv.index('--limit-mm-per-prompt')+1
            assert json.loads(argv[i])==dict(image=1,video=0)
            argv[i]='{"image":2,"video":0}' ''')
    replace(f,'sprint_eval.py','events.emit("dispatch",order=self.n,request=r.request_id,temperature=r.temperature,seed=r.seed,',
    '''events.emit("dispatch",order=self.n,request=r.request_id,temperature=r.temperature,seed=r.seed,
                    native=bool(r.native),images=len(im)if isinstance(im,tuple)else int(bool(im)),
                    native_open=r.native and r.prompt.count('<think>')==1 and '</think>'not in r.prompt,''')
    return f
if __name__=='__main__':build('native85',recipe())
