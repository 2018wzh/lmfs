"""Inputs for a teacher-side choice order and null-image audit. No unmasking or label exports."""
from grade_aux import src,pp,D,h
from harness.visual_recheck import build
from PIL import Image
from io import BytesIO
import json,zipfile,collections
def main():
    items=[];files={}
    for key,row in src().items():
        if row['kind']!='cast':continue
        im=(D.parent/'teaching_pair/qwen4'/row['image']).read_bytes()
        assert h(im)==row['meta']['image_sha256'] and row['meta']['split']=='train'
        with Image.open(BytesIO(im)) as picture:
            buf=BytesIO()
            Image.new('RGB',picture.size,pp.CAST_MASK_RGB).save(buf,format='PNG')
            blank=buf.getvalue()
        result=build(im,'cast',row['meta']['visible_tiles'])
        assert result is not None
        enlarged=result[0]
        ids={}
        for name,raw in [('original',im),('neutral',blank),('enlarged',enlarged)]:
            ids[name]=h(raw)
            files[h(raw)+'.png']=raw
        names=row['meta']['candidate_order']
        assert len(set(names))==9 and pp.parse_cast_candidates(row['prompt'])==names
        items.append(dict(key=key,names=names,images=ids))
    assert len(items)==32
    path=D/'cast_check.zip'
    with zipfile.ZipFile(path,'x')as z:
        for name,b in [('items.json',json.dumps(items,ensure_ascii=False).encode()),*files.items()]:
            e=zipfile.ZipInfo(name,(2026,12,25,0,0,0));e.external_attr=0o100600<<16
            z.writestr(e,b,compress_type=zipfile.ZIP_DEFLATED)
    print(h(path.read_bytes()),len(files))
if __name__=='__main__':main()
