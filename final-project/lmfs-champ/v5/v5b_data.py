"""Curriculum with book-level recall and varied contiguous gaps, independent of evaluation text."""
from pool import *
import collections
rng=random.Random(2026122401)
src=HERE/'raw/shijing.json'
assert v3.file_sha256(src)=='3c7ca54d59424542ada99adfcc85420287fbbd5c8a511e9baf705cb2b04051e7'
g=Gate(HERE/'b4')
for rec in json.loads(src.read_text('utf8')):
    title=rec['title']
    group='poem:'+title
    if split(group)!='train':continue
    lines=rec['content']
    if not lines or any('□' in l or '＿' in l for l in lines):continue
    # Keep each poem's contribution bounded. No official masking instances as input.
    slices=[]
    for width in [3,4,2,5]:
        if width<=len(lines):
            starts=list(range(len(lines)-width+1));rng.shuffle(starts)
            for i in starts[:2]:slices.append(lines[i:i+width])
    for x in slices:
        body='\n'.join(x)
        if len(body)>280:continue
        text=pp.strip_non_cjk(body)
        if not 12<=len(text)<=160:continue
        if x==lines or len(x)==3:
            g.add(row('poem',group,'[POEM]\n《诗经》'+rec['chapter']+'·'+rec['section']+'·'+title+'。请从“'+text[:5]+'”开始，连写接下来的'+str(len(text)-5)+'个汉字，不要标点。',text[5:],source='shijing305',mode='recall'))
        for side in [0,1]:
            cnt=sum(len(pp.strip_non_cjk(l)) for l in (x[:2] if side==0 else x[-2:]))
            cnt=min(cnt,len(text)-5)
            for n in sorted(set([cnt, cnt-rng.randint(1,4),len(text)-rng.randint(5,12)])):
                if not 12<=n<=84:continue
                first=0 if not side else len(text)-n
                pos=[i for i,c in enumerate(body) if pp.strip_non_cjk(c)]
                z=list(body)
                for index in pos[first:first+n]:z[index]='＿'
                prompt=pp.build_poem_prompt(''.join(z))
                gold=text[first:first+n]
                assert pp.reconstruct_poem(prompt,gold)==body
                g.add(row('poem',group,prompt,gold,source='shijing305',mode='context'))
per=collections.defaultdict(list)
rng.shuffle(g.rows)
for r in g.rows:per[r['meta']['group_id']].append(r)
g.rows=[r for b in per.values() for r in b[:12]]
rng.shuffle(g.rows)
g.save()
