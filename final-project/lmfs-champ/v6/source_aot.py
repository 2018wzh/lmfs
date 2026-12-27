"""Only public, hash-checked data for the local academic study. No images go into the runtime."""
import urllib.request, json, time, concurrent.futures, hashlib,sys,random
from pathlib import Path
from collections import Counter
here=Path(__file__).resolve().parent/'source_aot'
doc=json.loads((here/'metadata.json').read_text('utf8'))
assert doc['doi']['id']=='10.17632/fzrj2xc9rt.2' and doc['version']==2
def fetch(f):
    record=f['content_details']
    assert record['size']<15000000
    dest=here/f['filename']
    assert dest.resolve().parent==here.resolve()
    def verify(x):
        return len(x)==record['size'] and hashlib.sha256(x).hexdigest()==record['sha256_hash']
    if dest.is_file() and verify(dest.read_bytes()):return True
    for n in range(3):
        try:
            url=record['download_url']
            assert url.startswith('https://data.mendeley.com/public-files/datasets/fzrj2xc9rt/')
            req=urllib.request.Request(url,headers={'User-Agent':'Mozilla/5.0 LMFS academic study'})
            with urllib.request.urlopen(req,timeout=35) as z:data=z.read(record['size']+10)
            if not verify(data):raise ValueError('checksum')
            part=dest.with_suffix('.part')
            part.write_bytes(data)
            part.replace(dest)
            return True
        except Exception as e:
            if n==2:print(dest.name,type(e).__name__,str(e)[:90],flush=True)
            else:time.sleep(2+3*n)
    return False
if __name__=='__main__':
    files=[r for r in doc['files'] if r['filename'] in ['metadata.csv','READ ME.md','folder_hierarchy.txt']]
    with concurrent.futures.ThreadPoolExecutor(3) as ex: print('metadata',sum(ex.map(fetch,files)))
