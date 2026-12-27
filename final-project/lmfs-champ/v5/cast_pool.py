"""Named portraits, split by character before candidate lists or masking."""
from pool import *
from PIL import Image
g=Gate(HERE/'cast')
rng=random.Random(122323)
items=json.loads((HERE/'raw/cast_sources.json').read_text('utf8'))
omit=set('pyrewight alchemist seaorc elvishmarshal snowgolem campaign orcishshaman ladyoutlaw fleshgolem nagahunter taurochflagbearer taurochprotector taurochrider taurochstalwart taurochvanguard'.split())
items=[r for r in items if r['key'] not in omit]
assert len(set(r['name'] for r in items))==len(set(r['sha256'] for r in items))==len(items)
rng.shuffle(items)
for part,rows in [('dev',items[:10]),('check',items[10:20]),('train',items[20:])]:
    for i,rec in enumerate(rows):
        f=HERE/'raw/wesnoth'/rec['file']
        assert v3.file_sha256(f)==rec['sha256'] and rec['sha256'] not in g.ih
        with Image.open(f) as image:
            im=image.convert('RGBA')
            assert vd.pixel_hash(f.read_bytes()) not in g.ih
            im.thumbnail((384,384),Image.Resampling.LANCZOS)
            base=Image.new('RGB',(384,384),(221,225,232))
            base.paste(im,((384-im.width)//2,384-im.height),im)
        perm=list(range(1,10));rng.shuffle(perm)
        if perm[0]!=5:perm.insert(1,perm.pop(perm.index(5)))
        for j,count in enumerate([9,1,2,3,2,4]):
            if j==4:rng.shuffle(perm)
            tiles=perm[:count]
            masked=Image.new('RGB',base.size,'#142236')
            for k in tiles:
                rr,c=divmod(k-1,3)
                box=(c*128,rr*128,(c+1)*128,(rr+1)*128)
                masked.paste(base.crop(box),box)
            if len(masked.getcolors(100) or []) in range(1,8):continue
            names=rng.sample([x['name'] for x in rows if x!=rec],8)
            pos=(i+4*j)%9
            names.insert(pos,rec['name'])
            path='images/cast/'+digest(rec['key']+str(j))[:24]+'.png'
            (g.out/path).parent.mkdir(exist_ok=True,parents=True)
            masked.save(g.out/path)
            prompt=pp.build_cast_prompt('九宫格猜角色。根据已显示的图片猜角色名。已完成选格，直接回答。',names)
            assert pp.parse_cast_candidates(prompt)[pos]==rec['name']
            g.add(row('cast','wesnoth:'+rec['key'],prompt,chr(65+pos),path,source=rec['source'],basis=rec['basis'],character_id=rec['key'],source_image_hash=rec['sha256'],franchise='韦诺之战',candidate_order=names,visible_tiles=tiles),part)
g.save()
