"""Exchange the 64 picture transcription targets for 64 checked code-test triples.
Keep the MB parent, all 64 picture answers, 128 replay examples and optimizer fixed.
"""
from grade_aux import src,D,h,pp,SandboxPool,json,ast
from study_pool import C,gate
from short_math.build import tokenizer
from picture_grade import load,digest
from collections import Counter
from pathlib import Path
import hashlib,zipfile,os,re
def prepare():
    assert __debug__
    g=gate();t=tokenizer()
    ref=src()
    base=D/'transfer77.jsonl'
    assert digest(base)=='b988f7a91a6da70ea63b18bc7b188ff01318f60195a53a4b32f932cc9aafc11f'
    book=load(base)
    pool=D/'case_verified.json'
    assert digest(pool)=='e95d2a66b11dd45e512da9c6e39ae73ba53e26188864d62c3a3f114c928bce05'
    assert digest(D/'case_predictions.jsonl')=='63a51b60ef1b85c6260c69f049f5433f2526b707c5d95424845b35cbed0d0cf9'
    assert digest(D/'picture_train.zip')=='ece56d0f731e098f5f0ad6935ff44fa07317896cf349db6969fbe94b725f52e1'
    tests=json.loads(pool.read_bytes())
    options=[]
    groups=Counter();methods=Counter()
    root=D/'ptdata'
    for mode in ('audit','edge'):
        for key,x in sorted(tests.items()):
            if len(x[mode])!=3 or mode=='edge'and len(x['audit'])==3:continue
            assert ref[key]['kind']=='code'and ref[key]['meta']['split']=='train'
            code=ref[key]['target']
            name=ast.parse(code).body[0].name
            p=ref[key]['prompt'].removeprefix('[CODE]\n').partition('\n\n请从头输出')[0]
            assert 'def '+name+'('in p
            if mode=='edge':
                request='请写出3条合法的边界单元测试（空值、单元素、负数或零等），每行一条 '+chr(96)+'assert '+name+'(...) == ...'+chr(96)+'。\n不要使用浮点精确相等，不要导入随机/时间/文件模块，不要解释。'
            else:
                request='构造三条能区分常见错误实现的合法输入，检查重复、相邻边界或输出顺序。逐条核对正确输出。每行只写一条 assert '+name+'(...) == 预期值，参数和预期值均为字面量。不要浮点数、导入或解释。'
            target='\n'.join(x[mode])
            if len(t.encode(target,add_special_tokens=False).ids)>255:continue
            p=pp.PREFIXES['code_test']+'\n题目：\n'+p+'\n\n'+request+'\n'+pp.ANSWER_TRIGGER
            group=ref[key]['meta']['group_id']
            options.append((groups[group],mode,key,dict(id='case79_'+key[:24],prompt=p,target=target,kind='code',prefix='[TEST]',image='',
                meta=dict(split='train',group_id=group,teacher_mode=mode,source='qwen4_checked_assertions',input_sha=key))))
            groups[group]+=1
    eligible=[];skips=0
    with SandboxPool(1)as sb:
        for _,mode,key,x in sorted(options):
            if len(eligible)==64:break
            result=sb.verify_code(ref[key]['target'],tests[key][mode],1.8)
            assert result.get('passed')==3
            import copy
            trial=copy.copy(g);trial.ids=g.ids.copy();trial.pt=g.pt.copy()
            if not trial.admit(x,root):skips+=1;continue
            eligible.append(x);methods[mode]+=1;g=trial
    assert len(eligible)==64,len(eligible)
    items=[];images={}
    for r in book:
        if r['kind']=='picture'and r['prefix']=='[CHECK]':r=eligible.pop()
        else:assert g.admit(r,root),r['prefix']
        if r.get('image'):
            sig=digest(root/r['image'])
            assert sig==r['meta']['image_sha256']
            images[r['image']]=sig
        items.append(r)
    assert len(g.ids)==len(g.pt)==len(items)==256 and not eligible
    data=b''.join(json.dumps(r,ensure_ascii=False,separators=(',',':')).encode()+b'\n'for r in items)
    state=hashlib.sha256(b'train.jsonl\0'+hashlib.sha256(data).digest())
    for k,sig in sorted(images.items()):state.update(k.encode()+b'\0'+bytes.fromhex(sig))
    report=dict(picture_targets=64,tests=64,reference_verified=192,replay=128,object_index=True,rejected_options=skips,by_mode=methods,by_kind=Counter(r['kind']for r in items),train=h(data),dataset=state.hexdigest())
    print(report)
    (D/'cases79.jsonl').write_bytes(data)
    (D/'cases79.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':prepare()
