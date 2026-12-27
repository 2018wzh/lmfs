from w41prep import *
from w4gate import T
rng=random.Random(410)
a=[]
for x in rows(D/'cast_multimask_v2.jsonl'):
 m=x['meta']
 if len(m['visible_cells'])!=2:continue
 assert m['selection']=='same_gender_visible_rgb_l1' and x['bank52_leakage_hits']==0
 names=re.findall(r'^[A-I] (.+)$',x['prompt'],re.M)
 assert len(set(names))==9
 rng.shuffle(names)
 x['target']=x['final']='ABCDEFGHI'[names.index(m['character'])]
 x['prompt']=pp.build_cast_prompt('仅依据九宫格中当前公开的两格判断图中角色。',names)
 assert safe('cast',x['prompt'],x['target'],x['image'],D)
 a.append(x)
print('hard',len(a))
kl={x['id']:x for x in rows(S/'cast_kl.jsonl')}
for x in refs('cast'):
 if len(x['visible_cells'])!=2:continue
 k=kl[x['id']]
 assert k['image']==x['original_sha256'] and k['bank52_leakage_hits']==0 and k['model']=='qwen4-35b-a3b'
 assert len(k['probs'])==9 and abs(sum(k['probs'])-1)<1e-6
 p=x['input']['prompt']; f=x['input']['image']
 assert p.split('候选名单：')[1] in k['prompt'] and safe('cast',p,x['final'],f,T)
 z=row('cast','soft',p,x['final'])
 z.update(id=x['id'],image=f,image_sha256=sha((T/f).read_bytes()),probs=k['probs'])
 a.append(z)
save('cast_v9_contrastive.jsonl',a)
