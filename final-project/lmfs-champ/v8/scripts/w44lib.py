from factory18 import *
from w4gate import T
from collections import Counter,defaultdict
from fractions import Fraction as F
from tokenizers import Tokenizer
import ast
tok=Tokenizer.from_file(str(V/'tmp_mb/tokenizer.json'))
def length(t):return len(tok.encode(t,add_special_tokens=False).ids)
def batch(k):
 for p in sorted((T/k).glob('*.jsonl')):yield from rows(p)
dest=V/'data_v9_gpt_cot'
def run(t):
 assert sb.check_ast_compliance(t) is None
 d={};exec(t,d);return d
def save44(k,a):
 p=dest/f'v9_gpt_{k}_cot.jsonl'
 assert len(set(x['prompt'] for x in a))==len(a)>0
 for x in a:
  assert safe(x['kind'],x['prompt'],x['target'])
  x['bank52_leakage_hits']=0
 assert not check_file_leakage(p.name,a,idx)['bank52_leakage_hits']
 p.write_bytes(''.join(dump(x)+'\n' for x in a).encode())
 print(k,len(a),len(Counter(x['meta']['family'] for x in a)),max(length(x['target']) for x in a))
