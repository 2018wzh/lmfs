"""Acquire identifiable campaign portraits and Simplified Chinese names. Keep originals private."""
from pathlib import Path
import json,re,hashlib,urllib.request,concurrent.futures,time
from PIL import Image
p=Path(__file__).resolve().parent/'raw'
d=json.loads((p/'wesnoth.tree.json').read_text('utf8'))
assert d['sha']=='0daef94f259e1fc5bc2c20577810ec86e428b82a' and not d['truncated']
dest=p/'wesnoth';dest.mkdir(exist_ok=True)
files={a['path']:a for a in d['tree'] if a['type']=='blob'}
url="https://raw.githubusercontent.com/wesnoth/wesnoth/"+d['sha']+'/'
def grab(f):
    path=dest/f.replace('/','__')
    for i in range(3):
        try:
            data=path.read_bytes() if path.exists() else urllib.request.urlopen(url+f,timeout=22).read()
            assert hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==files[f]['sha']
            if not path.exists(): path.write_bytes(data)
            return path
        except Exception:time.sleep(1+i)
    return None
def key(s):return re.sub('[^a-z0-9]','',s.lower())
with concurrent.futures.ThreadPoolExecutor(5) as pool:
    po=[f for f in files if f.endswith('/zh_CN.po') and f.count('/')==2 and files[f]['size']<1600000]
    names={}
    for path in pool.map(grab,po):
        if path:
            for a,b in re.findall(r'^msgid "([A-Za-z \-\x27]{3,28})"\nmsgstr "([\u3400-\u9fff·]{2,16})"',path.read_text('utf8'),re.M):
                names.setdefault(key(a),[a,b,path.name])
    print(len(names),'strings',flush=True)
    unique={}
    for f in files:
        if not f.startswith('data/campaigns/') or '/images/portraits/' not in f or not f.endswith('.webp'):continue
        name=Path(f).stem
        for k in [key(name),key(re.split('[-_]',name)[0])]:
            if k in names and names[k][0][0].isupper() and k not in {'mage','ranger','warrior','commander','captain','shadow','scout','fighter','scroll','druid','archer','troll','maskeddwarf','champion','crab','lion','familiar','monster','dragon','ghost','skeleton','sword','naga','elvish','orcish','shaman','marksman','archer','zombie','human','mystic','horseman','outrider','rat','flanker','pathfinder','eye','guard','shyde','rider','leader','eyestalk','cave','wyrm','disguise','necromancer','lich','snowball','merman','orc','bone','dwarf','sun','tauroch','wolf','gryphon'}:
                if k not in unique or len(name)<len(Path(unique[k]).stem):unique[k]=f
                break
    records=[]
    for (k,f),original in zip(unique.items(),pool.map(grab,unique.values())):
        if not original:continue
        with Image.open(original) as im: im.verify()
        records.append(dict(key=k,name=names[k][1],original=names[k][0],translation=names[k][2],source=url+f,file=original.name,sha256=hashlib.sha256(original.read_bytes()).hexdigest(),basis='https://wiki.wesnoth.org/Wesnoth:Copyrights',scope='offline training only; GPL-2.0-or-later or CC-BY-SA-4.0 per project'))
    (p/'cast_sources.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),'utf8')
    print(len(records),[x['key'] for x in records])
