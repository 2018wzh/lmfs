from source_aot import *
import re
def selected():
    names={1:'阿尼',2:'阿尔敏',3:'埃尔文',5:'艾伦',7:'韩吉',8:'希斯特利亚',9:'让',10:'利威尔',11:'三笠',12:'莱纳',13:'萨莎'}
    rng=random.Random(122461)
    groups={}
    for i in names:
        group=[a for a in doc['files'] if re.fullmatch(f'{i:03}_'+r'\d+\.png',a['filename'])]
        groups[i]=rng.sample(sorted(group,key=lambda t:t['filename']),10)
    for j in range(10):
        for i in names:
            yield i,names[i],groups[i][j]
if __name__=='__main__':
    files=[r[2] for r in selected()]
    assert len(files)==110
    print('bytes',sum(f['content_details']['size'] for f in files),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        for i in range(0,len(files),11):
            n=sum(pool.map(fetch,files[i:i+11]))
            print('checked',i+11,'batch_ok',n,flush=True)
            if n==0:raise RuntimeError('source unavailable')
