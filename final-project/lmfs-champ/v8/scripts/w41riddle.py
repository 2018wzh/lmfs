from w41prep import *
from tokenizers import Tokenizer
tok=Tokenizer.from_file(str(out/'tokenizer.json'))
seeds={r['prompt']:r['target'] for r in rows(out/'seed.jsonl')}
a=[]
suffix='\n用<clue>写18字以内的解题线索</clue>，换行只写答案。'
for q,t in rows(out/'responses.txt'):
 m=re.fullmatch(r'<clue>([^<>\n]{3,18})</clue>\n([^\n]+)',t)
 assert m and seeds[q]==m[2]
 if len(tok.encode(t,add_special_tokens=False).ids)>25 or re.search('无法|不确定|谜底是|答案是|不合理|题目有误|猜测|不成立|可能是|不符合',m[1]):continue
 if not safe('riddle',q+suffix,t):continue
 x=row('riddle','qwen4_compact',q+suffix,t)
 x.update(id='w41_'+sha(q.encode())[:18],final=m[2])
 a.append(x)
assert len(a)==len(set(x['id'] for x in a))>=1000
save('riddle_cot_v9.jsonl',a)
