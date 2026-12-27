"""Construct the offline V8 case browser. Only pre-redacted, verified study records enter the file."""
from pathlib import Path
from collections import defaultdict,Counter
import hashlib,json,gzip,base64,sys,os
D=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
names={'base':'MB 原版','newbase':'MB 新对照','vh71':'V7.1 联合蒸馏',
'z7arcguard':'ARC 颜色校验','z7arconly':'ARC 连通区域','z7ce':'纯监督续训',
'z7cmid':'图谜半步迁移与三项校验','z7cmidbase':'图谜半步迁移与数学和代码校验',
'z7cpcase':'数学、ARC 和代码边界','z7cpcheck':'三项校验加诗经尾句','z7cpcheck2':'三项校验加代码自查',
'z7cpfull':'三项校验与动态预算原图','z7cproles':'三项校验与诗经、看图、谜语复核','z7cpt':'图谜迁移与三项校验',
'z7cptbase':'图谜迁移与数学和代码校验','z7cpzoom':'三项校验与动态放大','z7cqcase':'数学验算与代码边界',
'z7cvp':'联合蒸馏与三项校验','z7df':'动态预算原图','z7dz':'动态预算放大',
'z7ecases':'补充验算加三项校验','z7ejoint':'联合蒸馏加补充验算','z7emath':'数学扩展验算',
'z7eobjects':'数学扩展验算与 ARC','z7erapid':'补充验算与动态原图','z7etransfer':'图谜迁移与补充验算',
'z7ezoom':'补充验算与动态放大','z7fastjoint':'联合蒸馏与独立数学验算',
'z7ff':'固定 160 原图','z7flexproof':'独立验算与动态预算','z7floor':'最低 128 原图',
'z7floorzoom':'最低 128 放大','z7fz':'固定 160 放大','z7hreader':'抄录训练加联合蒸馏',
'z7hscript':'程序训练加联合蒸馏','z7jointparallel':'联合蒸馏与四路并行','z7lang':'仅语言蒸馏',
'z7mathonly':'独立数学验算','z7mb':'MB 配 V7.1 推理','z7proof':'数学与 ARC 验算',
'z7pttransfer':'图谜迁移','z7rallroles':'分科复核组合','z7rcases':'代码边界测试',
'z7rcodepair':'代码自查与测试','z7rconfirm':'角色反序复核','z7rdebias':'角色空图校正',
'z7rdetail':'角色可见格放大','z7reader':'矩阵抄录训练','z7rlangroles':'诗经、看图、谜语复核',
'z7rpict':'图谜多视角复核','z7rprior':'多项验算和角色复核','z7rreference':'分科实验对照',
'z7rselfreview':'代码自查','z7rtails':'诗经尾句锚点','z7rword':'谜语线索复核','z7safe':'颜色与数值精度校验',
'z7script':'短程序训练','z7vis':'仅视觉蒸馏','z7tref':'断言训练基线','z7tcase':'断言训练与数学验算',
'z7tmix':'断言训练与三项校验','z7tcore':'断言训练与扩展验算','z7tflex':'断言训练与动态预算',
'z7jplain':'区域关系对照','z7jrelation':'额外 ARC 规则','z7jdetail':'额外 ARC 规则与动态放大',
'z7jread':'额外 ARC 规则与文字复核','z7jshort':'额外 ARC 规则与诗经尾句',
'z7jall':'多项复核与动态放大','z7jmin':'ARC 扩展与诗经动态预算','z7jconfirm':'ARC 与双重解纷'}
names.update(z7nsview='新监督 · 原生思考与自主取图',z7nsplain='新监督 · 纯原生思考',z7nsoff='新监督 · 关闭原生思考')
for name,title in dict(half='半步',quarter='四分之一步',high='四分之三步',retain='保持训练',low='低学习率保持训练',
    upper='仅上半层',lower='仅下半层',attn='仅注意力',mbfree='MB 自主取图',mbpick='MB 限选取图',
    narrow='分歧优先',long='较长预算',quality='文字复核',off='MB 原生关闭',mbplain='MB 纯原生思考').items():
    names['z7y'+name]='学生原生 · '+title
for name,title in dict(prompt='自主动作提示',schema='结构化动作',guided='限定选区',long='多科追加复核',light='四分之一步自主动作',
    lstruct='四分之一步结构化动作',half='半步动态放大',halfplain='半步原图',infocus='原生补训',upper='仅上半层',
    attn='仅注意力',retain='低学习率保持',joint='保持与多科复核',urgent='数学限定选区').items():
    names['z7i'+name]='原生对照 · '+title
for code,stem in [('m','MB'),('p','图谜半步'),('v','VH71')]:
    for flag,title in [('base','分歧对照'),('ordered','正反序盲选'),('recalc','追加计算'),('both','两种方式共同复核')]:
        names['z7u'+code+flag]=stem+' · '+title

def build(snapshot,focus,file,parts,badge):
    r=json.loads((D/(snapshot+'.json')).read_bytes())
    s=json.loads((D/(snapshot+'_runs.json')).read_bytes())
    assert r['snapshot']==sha(json.dumps(s,sort_keys=True).encode())
    validate=set(s['runs'])
    metadata={};compressed={};allrows=0
    subject_ids=None
    for part in parts:
        manifest=json.loads((D/(part+'.json')).read_bytes())
        data=D/manifest['file'];assert data.parent==D and sha(data.read_bytes())==manifest['sha']
        batch=defaultdict(list)
        with gzip.open(data,'rt',encoding='utf8')as stream:
            for line in stream:
                v=json.loads(line)
                name=v.pop('run')
                if name not in validate:continue
                batch[name].append(v)
        for name,rows in batch.items():
            assert len(rows)==392 and name not in metadata
            ids={x['id'] for x in rows}
            if subject_ids is None:subject_ids=ids
            assert ids==subject_ids and len(ids)==392
            cfg=s['runs'][name]
            assert abs(sum(15 if t['kind']in ('cast','code')else 10 for t in rows if t['final']=='correct')/28-cfg['score'])<1.e-6
            assert Counter(t['kind']for t in rows)==dict.fromkeys(cfg['subjects'],56)
            metadata[name]=dict(seed=cfg['seed'],score=cfg['score'],model=cfg['model'],slot=cfg['slot'],
                retained=244-len(cfg['missed_stable']),peak=cfg['peak'],p95=cfg['ms95'])
            raw=json.dumps(rows,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
            compressed[name]=base64.b64encode(gzip.compress(raw,compresslevel=5,mtime=0)).decode()
            allrows+=len(rows)
    assert validate==metadata.keys()
    groups=dict(r['families'],base=r['baseline'])
    if r['fresh_control']:groups['newbase']=r['fresh_control']
    assert focus in groups
    pack={};done=set()
    for k,v in sorted(groups.items(),key=lambda kv:(kv[0]!=focus,kv[0]!='base',-kv[1]['avg'])):
        pack[k]=dict(avg=v['avg'],tags=v['tags'],title=names.get(k,k))
        done.update(v['tags'])
    for t in sorted(validate-done):
        pack[t]=dict(avg=metadata[t]['score'],tags=[t],title='单轮 · '+t)
    info=dict(focus=focus,badge=badge,runs=metadata,groups=pack)
    def sj(x):return json.dumps(x,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('<',r'\u003c')
    text=(D/'review_template.html').read_text('utf8')
    assert text.count('@@META@@')==text.count('@@RECORDS@@')==1
    body=text.replace('@@META@@',sj(info)).replace('@@RECORDS@@',sj(compressed))
    path=D/file
    with path.open('xb')as out:out.write(body.encode())
    print(file,len(pack),len(compressed),allrows,path.stat().st_size,sha(path.read_bytes()))
if __name__=='__main__':build(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[5:],sys.argv[4])
