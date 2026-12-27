from cases import *
import torch,time,sys,os
from transformers import AutoProcessor,AutoModelForImageTextToText
name=sys.argv[1]
q=name.startswith('Q')
path='/data/lmfs2026/base-models/'+name
torch.set_num_threads(4)
proc=AutoProcessor.from_pretrained(path,local_files_only=True)
tok=proc.tokenizer
tok.padding_side='left'
if tok.pad_token_id is None:tok.pad_token=tok.eos_token
model=AutoModelForImageTextToText.from_pretrained(path,dtype=torch.bfloat16,device_map={'':'cuda:0'},local_files_only=True).eval()
print(name,torch.cuda.get_device_name(),torch.cuda.memory_allocated(),flush=True)
@torch.inference_mode()
def run(items,limit=None):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    ims=[decode(x['img']) for x in items if x['img']]
    mark='<|vision_start|><|image_pad|><|vision_end|>' if q else '<start_of_image>'
    texts=[(mark+'\n' if x['img'] else '')+x['txt']+'\n答案：' for x in items]
    args=proc(text=texts,images=(ims if q else [[im] for im in ims]) or None,return_tensors='pt',padding=True).to('cuda',dtype=torch.bfloat16)
    out=model.generate(**args,max_new_tokens=limit or items[0]['n'],do_sample=False,pad_token_id=tok.pad_token_id,stop_strings=['\n\n\n','\n问题：','\n题目：','\nQuestion:','\n答案：']+(['\n'] if items[0]['kind'] in ('cast','riddle','object','math','picture') else []),tokenizer=tok)
    gen=out[:,args.input_ids.shape[1]:].cpu().tolist()
    ans=tok.batch_decode(gen,skip_special_tokens=True)
    dt=time.perf_counter()-t
    for x,a,ids in zip(items,ans,gen):
        while len(ids)>1 and ids[-1]==tok.pad_token_id:ids.pop()
        yield dict(id=x['id'],kind=x['kind'],answer=a.strip(),tokens=len(ids),seconds=dt,batch=len(items),peak=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved(),tiles=x['tiles'])
items=pending(name+'-arc-single')
items=[x for x in items if x['kind']=='arc' and x['id'].startswith('01-')]
for x in items:x['txt']+='\n最终答案必须是一个合法的 JSON 二维数字数组。直接输出数组，第一字符为 [，最后一个字符为 ]。不要分析、解释、Markdown、代码围栏或其他文字。\nReturn only the final JSON 2D array, no explanation or markdown.'
items.sort(key=lambda x:(x['kind'],len(x['txt'])))
if items:
    for v in [False,True]:
        z=next((x for x in items if bool(x['img'])==v),None)
        if z:print(list(run([z],4)),flush=True)
import itertools
for k,g in itertools.groupby(items,key=lambda x:(x['kind'],bool(x['img']))):
    group=list(g)
    bs=int(os.getenv('BS','8'))
    while group:
        part=group[:bs]
        try:rows=list(run(part))
        except torch.cuda.OutOfMemoryError:
            if bs==1:raise
            bs//=2
            torch.cuda.empty_cache()
            continue
        with open(name+'-arc-single.jsonl','a',encoding='utf8') as f:
            for r in rows:print(json.dumps(r,ensure_ascii=False),file=f)
        print(k,rows[0]['id'],rows[0]['seconds'],rows[0]['answer'][:60],flush=True)
        group=group[bs:]




