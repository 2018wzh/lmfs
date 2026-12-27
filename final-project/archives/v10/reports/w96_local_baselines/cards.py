import sys,json,hashlib,gzip
from pathlib import Path
sys.path.insert(0,str(Path('../../pre_clean_w88_backup/runtime_v10').resolve()))
from contracts.build_split_manifest import read_cards
m=json.loads(Path('../../pre_clean_w88_backup/runtime_v10/contracts/split_manifest.json').read_bytes())
q={f'bank-{b}-{j:02}':c for b in m['splits']['dev'] for j,c in enumerate(read_cards(Path('../../../../final-bench/full/benchmark/banks')/b/'cards.json',m['bank_sha256'][b]),1) if c['kind']!='object'}
from collections import Counter
assert len(m['splits']['dev'])==28 and Counter(c['kind'] for c in q.values())==dict.fromkeys('arc picture poem riddle math code cast'.split(),56)
assert set(q)=={json.loads(l)['id'] for l in Path('../w89_ecnu_dev28/ecnu-max.jsonl').read_text('utf8').splitlines()}
if __name__=='__main__':
 with gzip.open('dev.gz','wt',encoding='utf8') as f:json.dump([(i,c['prompt'],c['image']) for i,c in q.items()],f)
 from eval import eval_dev as ev
 print(ev.__file__)
