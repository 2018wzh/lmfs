import json,hashlib,sys,collections
from pathlib import Path
from transformers import AutoProcessor
from train.train_lora import prepare
base=Path('data')
source=base/sys.argv[1]
rows=[json.loads(l) for l in source.read_text().splitlines()]
p=AutoProcessor.from_pretrained('base',local_files_only=True)
lens=[]
for row in rows:
    if row.get('image'):
        assert hashlib.sha256((base/row['image']).read_bytes()).hexdigest()==row['meta']['image_sha256']
    _,labels,_=prepare(row,p,'cpu',8192,False,base)
    lens.append(labels.numel())
print(json.dumps(dict(n=len(rows),max_length=max(lens),kind=collections.Counter(r['kind'] for r in rows),sha256=hashlib.sha256(source.read_bytes()).hexdigest())))
