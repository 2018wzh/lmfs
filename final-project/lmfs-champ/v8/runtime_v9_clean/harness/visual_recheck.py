"""One-hop visual reinspection of the current public image only."""
from __future__ import annotations
import asyncio,base64,io,math,os,time,hashlib,re
from PIL import Image,ImageOps
from harness import trace_log

def read_public_image(data):
    if isinstance(data,str):
        if not data.startswith('data:image/') or ';base64,' not in data or len(data)>18_000_000:
            raise ValueError('expected embedded image')
        data=base64.b64decode(data.split(',',1)[1],validate=True)
    if not isinstance(data,bytes) or not data or len(data)>12_000_000:
        raise ValueError('invalid image')
    with Image.open(io.BytesIO(data)) as im:
        w,h=im.size
        if min(w,h)<48 or w*h>6_000_000 or max(w,h)>4096:
            raise ValueError('unsupported size')
        return ImageOps.exif_transpose(im).convert('RGB')

def detail_box(im):
    """Find a dense group of small contrast edges. Ties prefer the center."""
    import numpy as np
    thumb=im.convert('L')
    thumb.thumbnail((224,224),Image.Resampling.BILINEAR)
    x=np.asarray(thumb,dtype=np.float32)
    edges=np.zeros_like(x)
    edges[:,1:]+=np.abs(np.diff(x,axis=1))
    edges[1:,:]+=np.abs(np.diff(x,axis=0))
    e=np.clip((edges-14.)/76.,0,1)
    h,w=e.shape
    total=float(e.sum())
    if total<12 or total>0.68*h*w:return None
    integral=np.pad(e.cumsum(0).cumsum(1),((1,0),(1,0)))
    rh,rw=max(1,round(h*.48)),max(1,round(w*.48))
    sums=integral[rh:,rw:]-integral[:-rh,rw:]-integral[rh:,:-rw]+integral[:-rh,:-rw]
    yy,xx=np.indices(sums.shape)
    center=((yy+rh/2)/h-.5)**2+((xx+rw/2)/w-.5)**2
    i,j=np.unravel_index(int((sums-center*.10*total).argmax()),sums.shape)
    area_share=float(sums[i,j])/total
    if area_share<.29:return None
    return (max(0,int((j-.025*w)*im.width/w)),max(0,int((i-.025*h)*im.height/h)),
            min(im.width,math.ceil((j+rw+.025*w)*im.width/w)),min(im.height,math.ceil((i+rh+.025*h)*im.height/h)))

def _compose(im,role,tiles):
    w,h=im.size
    if role=='cast':
        # Never use neighboring pixels even at the boundary. Enforce the
        # current visible-tile set before resizing, no source gallery access.
        if not isinstance(tiles,(list,tuple)) or len(tiles) not in (2,3) or any(
                type(t)!=int or t not in range(1,10) for t in tiles) or len(tiles)!=len(set(tiles)):
            return None
        side=256 if len(tiles)==2 else 224
        canvas=Image.new('RGB',(side*len(tiles),side),'#142236')
        for n,t in enumerate(tiles):
            y,x=divmod(t-1,3)
            crop=im.crop((x*w//3,y*h//3,(x+1)*w//3,(y+1)*h//3))
            crop=ImageOps.contain(crop,(side-8,side-8),Image.Resampling.LANCZOS)
            import os
            if os.getenv("V8_CAST_CLAHE")=="1":
                import cv2, numpy as np
                lab=cv2.cvtColor(np.asarray(crop.convert("RGB")),cv2.COLOR_RGB2LAB)
                lab[:,:,0]=cv2.createCLAHE(2.,(8,8)).apply(lab[:,:,0])
                crop=Image.fromarray(cv2.cvtColor(lab,cv2.COLOR_LAB2RGB))
            canvas.paste(crop,(n*side+(side-crop.width)//2,(side-crop.height)//2))
        return canvas,dict(layout='visible_tiles',tiles=list(tiles))
    if role not in ('math','picture'):return None
    box=detail_box(im)
    if box is None:return None
    # A single two-panel input respects the arena's one-image-per-request cap.
    # Preserve all public context in the first panel.
    original=ImageOps.contain(im,(544,480),Image.Resampling.LANCZOS)
    ow,oh=original.size
    detail=ImageOps.contain(im.crop(box),(ow,oh),Image.Resampling.LANCZOS)
    vertical=ow>oh
    target=(ow,oh*2+6) if vertical else (2*ow+6,oh)
    canvas=Image.new('RGB',target,(255,255,255))
    canvas.paste(original,(0,0))
    ox,oy=(0,oh+6)if vertical else (ow+6,0)
    canvas.paste(detail,(ox+(ow-detail.width)//2,oy+(oh-detail.height)//2))
    if vertical:canvas.paste((104,104,104),(0,oh+2,ow,oh+4))
    else:canvas.paste((104,104,104),(ow+2,0,ow+4,oh))
    return canvas,dict(layout='below' if vertical else 'right',roi=list(box))

def build(data,role,tiles=()):
    im=read_public_image(data)
    result=_compose(im,role,tiles)
    if result is None:return None
    canvas,meta=result
    dest=io.BytesIO()
    canvas.save(dest,format='PNG',compress_level=2)
    raw=dest.getvalue()
    return raw,dict(meta,size=list(canvas.size),sha256=hashlib.sha256(raw).hexdigest())

def note(session,event,**data):
    trace_log.emit(event,**data)
    if not hasattr(session,'v71_log'):session.v71_log=[]
    if len(session.v71_log)<40:session.v71_log.append(dict(event=event,**data))

async def review_view(session,role,why,deadline):
    """Return a new view and an instruction, or None. No image contents are logged."""
    from harness.v8 import on
    from harness import v9
    if not (role=='cast' and (on('CAST_STITCH_ORIG') or v9.trial('CAST_MULTI_CROP') or (why == 'pair' and v9.enabled('CAST_PAIRWISE')))) and os.getenv('V71_IMAGES')!='1' and not (role=='cast' and (os.getenv('V76_CAST_DETAIL')=='1' or os.getenv('V76_CAST_CONFIRM')=='1')):return None
    snapshot=session.generation_id
    img=session.state.get('image')
    tiles=tuple(session.state.get('tiles') or ())
    def active():
        return (session.is_current(snapshot) and not session.opponent_active and
                session.state.get('image') is img and tuple(session.state.get('tiles')or())==tiles)
    def skip(reason):
        note(session,'visual_view',task=role,trigger=why,status=reason)
    rem=min(deadline-time.monotonic(),session.safe_remaining_ms()/1000)
    if not active() or not img or rem<.35:return skip('not_ready')
    started=time.monotonic()
    try:
        result=await asyncio.wait_for(asyncio.to_thread(build,img,role,tiles),timeout=min(.18,rem-.22))
    except asyncio.CancelledError:raise
    except Exception as err:return skip(type(err).__name__)
    if not result:return skip('no_detail')
    if not active() or min(deadline-time.monotonic(),session.safe_remaining_ms()/1000)<.20:return skip('expired')
    data,meta=result
    note(session,'visual_view',task=role,trigger=why,status='prepared',
         ms=round((time.monotonic()-started)*1000,2),**meta)
    caption={'below':'The top panel is the full picture. The bottom is a magnified crop of the SAME picture.',
             'right':'The left panel is the full picture. The right is a magnified crop of the SAME picture.',
             'visible_tiles':'Only the already revealed tiles are shown, enlarged.'}
    if role=='picture':
        detail='下半部' if meta['layout']=='below' else '右半部'
        instruction=f'{detail}是同一原图的放大细节，不能重复计数。按完整原图的位置与题目要求作答。'
    else:instruction=caption[meta['layout']]+' Never count the same object twice.'
    return data,instruction
