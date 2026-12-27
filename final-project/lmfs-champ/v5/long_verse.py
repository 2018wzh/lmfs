"""Measure and cover multi-stanza gaps with the same title-level split as verses.py."""
from pool import *
src=HERE/'raw/shijing.json'
assert v3.file_sha256(src)=='3c7ca54d59424542ada99adfcc85420287fbbd5c8a511e9baf705cb2b04051e7'
verses=json.loads(src.read_text('utf8'))
current=[r for r in load(HERE/'s1/train.jsonl') if r['kind']=='poem']
seen={(r['prompt'],r['target']) for r in current}
print('S1 length bins',Counter(len(r['target'])//10*10 for r in current))
g=Gate(HERE/'long_verse')
for poem in verses:
    group='poem:'+poem['title']
    if split(group)!='train':continue
    lines=poem['content']
    for i in range(len(lines)):
        for width in (2,3,4):
            if i+width>len(lines):continue
            for side in (0,1):
                start=i-(1-side)
                end=i+width+side
                if start<0 or end>len(lines):continue
                context=lines[start:end]
                full='\n'.join(context)
                if '□' in full or '＿' in full:continue
                target=''
                for k in range(i-start,i-start+width):
                    target+=pp.strip_non_cjk(context[k])
                    context[k]=''.join('＿' if pp.strip_non_cjk(c) else c for c in context[k])
                if not 24<=len(target)<=72:continue
                prompt=pp.build_poem_prompt('\n'.join(context))
                if (prompt,target) in seen:continue
                assert pp.reconstruct_poem(prompt,target)==full
                g.add(row('poem',group,prompt,target,source='chinese-poetry/诗经/shijing.json',title=poem['title'],first=i,width=width,usage_basis='MIT; see raw/LICENSE'))
g.save()
print('new bins',Counter(len(r['target'])//10*10 for r in g.rows))
