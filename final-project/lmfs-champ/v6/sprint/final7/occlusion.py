"""Build an image intervention with identical overviews for the two expressions of each pair.
The only source of variant-specific digits is the student-requested region of the original drawing.
"""
from pathlib import Path
from hashlib import sha256
from collections import Counter,defaultdict
import json,zipfile,io
from PIL import Image,ImageDraw
import numpy as np
D=Path(__file__).resolve().parent
def preview(public):
    im=Image.open(io.BytesIO(public)).convert('RGB')
    a=np.asarray(im)
    yy,xx=np.where(a[:,:,0]<100)
    y,x=(int(yy.min())+int(yy.max()))//2,(int(xx.min())+int(xx.max()))//2
    assert int(yy.max()-yy.min())==130 and int(xx.max()-xx.min())==340
    # Delete every digit on the synthetic card, leaving its outline and location unchanged.
    ImageDraw.Draw(im).rectangle((x-156,y-45,x+156,y+45),fill='white')
    buf=io.BytesIO();im.save(buf,format='PNG')
    return buf.getvalue()
def build():
    assert sha256((D/'fine.zip').read_bytes()).hexdigest()=='a3ededae5c3f9acae8cef4428597b53f33d202729790a609d4f9aed2e9abf49b'
    ref=json.loads((D/'fine_truth.json').read_bytes())
    files=defaultdict(list)
    with zipfile.ZipFile(D/'fine.zip')as z:
        for t in json.loads(z.read('items.json')):
            x=ref[t['id']]
            files[x['pair']].append((sha256(preview(z.read(t['image']))).hexdigest(),x['answer']))
    assert len(files)==54 and all(len(v)==2 and v[0][0]==v[1][0]and v[0][1]!=v[1][1]for v in files.values())
    print('paired overviews identical',len(files))
    s=(D/'fine_probe.py').read_text()
    assert sha256(s.encode()).hexdigest()=='c89864dc18a160fa9c5fd04851ec254afd55074addcc1ede9363ce727439cebe'
    helper=(D/'occlusion.py').read_text().split('def preview(public):')[1].split('def build():')[0]
    s=s.replace('import collections','import collections\nfrom PIL import Image,ImageDraw\nimport numpy as np,io\ndef preview(public):'+helper,1)
    s=s.replace("'z7native4','z7retain'","'z7native4','z7retain','z7retainlow'")
    s=s.replace("                im=Image.open(io.BytesIO(public)).convert('RGB')","                masked=preview(public)\n                im=Image.open(io.BytesIO(masked)).convert('RGB')")
    a=s.index('                # A resolution-degraded')
    b=s.index('                if idx%2:',a)
    s=s[:a]+'''                low,test_box=nt.zoom(masked,action)
                assert test_box==rect
                data=[('low',low),('high',high)]
'''+s[b:]
    assert s.count('masked=preview(public)')==1 and 'def preview(public):'in s
    compile(s,'intervene.py','exec')
    (D/'intervene.py').write_bytes(s.encode())
    print(sha256(s.encode()).hexdigest())
if __name__=='__main__':build()
