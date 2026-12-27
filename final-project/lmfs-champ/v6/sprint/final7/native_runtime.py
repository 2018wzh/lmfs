"""Packaging for the two-image native lane. Source flags are opt-in; standard requests are byte-identical."""
from pathlib import Path
from policy81 import make
from make_runner import D,build,replace
def create():
    f=make()
    f['harness/native_turn.py']=(D/'native_turn.py').read_bytes()
    p='serving/backend.py'
    f[p]=f[p].replace(b'\r\n',b'\n')
    replace(f,p,'    stop: tuple[str, ...] | None = None','    stop: tuple[str, ...] | None = None\n    native: bool = False')
    replace(f,p,'        endpoint, body = self._body(request.prompt, request.image, **payload)','''        if request.native:
            from harness.native_turn import native_body
            endpoint,body=native_body(self.model,request.prompt,request.image,_image_uri,payload)
        else:
            endpoint, body = self._body(request.prompt, request.image, **payload)''')
    replace(f,'sprint_eval.py','        data=im.encode() if isinstance(im,str) else im','''        data=im.encode() if isinstance(im,str) else im
        if isinstance(data,tuple):
            data=b"".join(hashlib.sha256(z.encode()if isinstance(z,str)else z).digest()for z in data)''')
    replace(f,'launch.py','{"image":1,"video":0}','{"image":2,"video":0}')
    replace(f,'launch.py','"V80_", "V81_"','"V80_", "V81_", "V82_"')
    replace(f,'launch.py',"extras={'V81_RELATION'", "extras={'V82_ON','V82_VIEW','V82_TEXT','V82_LONG','V82_FUSED','V81_RELATION'")
    return f
if __name__=='__main__':build('native82',create())
