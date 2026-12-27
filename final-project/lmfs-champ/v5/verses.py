from pool import *
src=HERE/'raw/shijing.json'
assert v3.file_sha256(src)=='3c7ca54d59424542ada99adfcc85420287fbbd5c8a511e9baf705cb2b04051e7'
poems=json.loads(src.read_text('utf8'))
assert len(poems)==305
gate=Gate(HERE/'verses')
for i,p in enumerate(poems):
    blocks=p['content']
    for j,line in enumerate(blocks):
        if len(blocks)==1:continue
        for offset in (0,1):
            if j+offset>=len(blocks) or j+offset<1:continue
            start=j+offset-1
            pair=blocks[start:start+2]
            full='\n'.join(pair)
            if '□' in full or '＿' in full:continue
            for hint in (0,3):
                if hint and (j+i)%3:continue
                ans=pp.strip_non_cjk(line)[hint:]
                if not 4<=len(ans)<=95:continue
                chars=list(line)
                n=0
                for ix,c in enumerate(chars):
                    if pp.strip_non_cjk(c):
                        if n>=hint:chars[ix]='＿'
                        n+=1
                pair[j-start]=''.join(chars)
                prompt=pp.build_poem_prompt('\n'.join(pair))
                assert pp.reconstruct_poem(prompt,ans)==full
                gate.add(row('poem','poem:'+p['title'],prompt,ans,title=p['title'],chapter=p['chapter'],source='chinese-poetry/诗经/shijing.json',line=j,hint=hint,usage_basis='MIT; see raw/LICENSE'))
gate.save()
