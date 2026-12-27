import sys,json,yaml,requests
from pathlib import Path
sys.path.insert(0,str(Path('../../pre_clean_w88_backup/runtime_v10').resolve()))
from contracts.build_split_manifest import read_cards
m=json.loads(Path('../../../../lmfs-champ/contracts/split_manifest.json').read_bytes())
def cards():
 for b in m['splits']['dev']:
  for j,c in enumerate(read_cards(Path('../../../../final-bench/full/benchmark/banks')/b/'cards.json',m['bank_sha256'][b]),1):
   if c['kind']!='object': yield f'bank-{b}-{j:02}',c

from collections import Counter
q=dict(cards())
print(Counter((c['kind'],bool(c['image'])) for c in q.values()))
d=yaml.safe_load((Path.home()/'.omp/agent/models.yml').read_text('utf8'))['providers']['ecnu']
print([(x['id'],x.get('cost'),x.get('input')) for x in d['models']])
base=d['baseUrl'].rstrip('/')
assert base.startswith('https://chat.ecnu.edu.cn/')
h={'Authorization':'Bearer '+d['apiKey']}
if __name__=='__main__':
 r=requests.get(base+'/models',headers=h,timeout=15,allow_redirects=False)
 print(r.status_code,[x['id'] for x in r.json()['data']] if r.ok else '')
