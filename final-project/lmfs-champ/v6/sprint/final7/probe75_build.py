"""Extend only the training-side evaluator; use the two extra controlled reading prompts."""
from pathlib import Path
from hashlib import sha256
D=Path(__file__).resolve().parent
def build():
    src=(D/'branch_probe.py').read_bytes()
    assert sha256(src).hexdigest()=='2290525973225ed9a05e63f949ea8a92f5f473f618c6f94a434cc643dd58b0ec'
    s=src.decode()
    for a,b in [
        ("'z7ce','z7lang','z7vis'","'z7ce','z7lang','z7vis','z7reader','z7script','z7hreader','z7hscript'"),
        ("    assert w.HOUSE==D and g in w.UUIDS","    assert w.HOUSE==D and g in w.UUIDS and not w.LOCAL"),
        ("                outputs=await call(requests)",'''                # Preserve the original first two rounds. The extra audit runs afterwards.
                outputs=await call(requests)
                readers=[]
                if task.kind!='angle':
                    detail="Use 1 for blue and 0 for white." if task.kind=="percent" else "Each printed number is one cell. Ignore shading."
                    p="[CHECK]\\nTranscribe the entire grid as a nested JSON array of integers, one array per row from top to bottom, cells left to right. "+detail+" Output only the array."
                    readers=await call([Req(p,image=blob,max_tokens=160),Req(p.removeprefix("[CHECK]\\\\n"),image=blob,max_tokens=160)])'''),
        ('return dict(id=v[\'id\'],direct=direct','return dict(id=v[\'id\'],readers=readers,direct=direct')]:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    s=s.replace('removeprefix("[CHECK]\\\\n")','removeprefix("[CHECK]\\n")')
    assert s.count('[CHECK]\\n')==2
    compile(s,'probe75.py','exec')
    (D/'probe75.py').write_bytes(s.encode())
    print(sha256(s.encode()).hexdigest())
if __name__=='__main__':build()
