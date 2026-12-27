"""Build the offline V7 audit from anonymous observations and reviewer annotations only."""
from index_cases import *

GATES={'no_executable_support':'未找到支持原生结果的程序簇','confirmed':'与原选一致','selected':'采用有程序支持的原生答案','keep_verified':'保护原有结论','new_proposal':'提出新备选，再交原仲裁器','no_consensus':'三解分歧，第三解未进两序比较'}
STATE={'ok':'两轮命中','miss':'两轮判错','swing':'两轮分歧','review':'两轮待审'}
def neat(t):
    return t.strip().replace('；','。').replace('; ','。').replace('：','，').replace('。。','。')
def explain(k,r):
    p=r['proof'];seen=p['reserve']
    notes=[]
    if seen:
        if k=='cast':
            notes.append('三种排列中有首选能计分，均值选错。'+('严格多数也命中。'if 'majority'in seen else ''))
        elif k=='object':notes.append('列表后位命中，首位未中。')
        else:notes.append('未选的'+'、'.join(FIND[n]for n in seen)+'符合本轮判分。')
    if k=='math':
        if p.get('matched_asts'):
            notes.append('匹配的簇含'+str(sum(p['matched_asts']))+'种程序结构'+('，来源为 '+'、'.join(p['matched_slots'])if p['matched_slots']else '')+'。')
        if p.get('close_error'):notes.append('终答与题库值差距小于 10⁻⁹，严格十进制判分仍不相等。')
        if p.get('sign_error'):notes.append('终答仅符号相反。')
    if k=='arc':
        if p.get('bad_shape'):notes.append('输出形状与判分目标不一致。')
        if 'cell_errors'in p:notes.append(f"尺寸吻合，{p['cell_errors']} 格不同，颜色集合"+('一致。'if p['same_palette']else '也不同。'))
        if 'correct_votes'in p:notes.append(f"已还原的方向票中有 {p['correct_votes']} 票命中。")
    if 'verse_diff'in p:notes.append('归一化后与可接受的等长文本有 '+str(p['verse_diff'])+' 个位置不同。'if p['verse_diff']!=None else '归一化后没有等长的可接受文本。')
    if k=='code':
        if 'tests'in p:notes.append('终答在 Dev 判分测试中通过 '+p['tests']+'，与学生自测分开统计。')
        if r['final']!='correct':notes.append('未找到同题已获分的同文备用程序，其他程序是否可获分仍未知。')
    if k in ('picture','riddle') and r['final']=='review':notes.append('只确认未通过自动匹配，语义判定仍待人工复核。')
    if r['final']!='correct' and not seen and k not in ('object','code'):
        notes.append('已查范围内未确认同轮有可计分的遗漏候选。')
    if r['final']=='correct' and r['fast']!='correct':notes.append('复核把快答未得分的题改对。')
    if r['final']=='correct' and not notes:notes.append('快答和终答均计分。')
    return ''.join(notes)
def object_note(i,r,meta):
    q=r['a']['proof']
    n=q['count']
    win=q['final']=='correct';late=bool(q['reserve'])
    assert r['same'] and meta['identical'] and q['count']==r['b']['proof']['count']
    cause='首猜命中' if win else '漏选后位' if late else '只给一个候选' if n==1 else '列表未覆盖'
    if win:diagnosis='两轮首位都通过严格匹配。没有提问环节，不能据此推断实战命中率。'
    elif late:diagnosis='两轮都列出了可计分名称，但排序把它放在首位之后。单次列举没有后续纠错。'
    elif n==1:diagnosis='只解析到一个名称且未匹配。没有其他可比较假设，现有输出无法区分线索读错和知识不足。'
    else:diagnosis='两轮的五个名称完全相同，均未匹配。仅调整这份列表的顺序无法命中。'
    def show(z):
        item=r[z]['proof']
        return f"一次生成 {item['tokens']}/{item['limit']} token，正常结束。单行解析出 {n} 个不同名称，首位{LABEL[item['final']]}。"
    return dict(cause=cause,a=show('a'),b=show('b'),diagnosis=diagnosis,
      next='用独立互动局估计一次追问能排除多少假设，分别统计首次出手轮次、问答重复和胜率。' if not late else '在互动环境中加入区分前列假设的追问，再检验首猜排序。')
def annotate():
    x=read('observations.json')
    docs={}
    for k in SUB:
        block=read(k+'.json')
        assert len(block)==56 and block.keys()=={i for i,r in x.items() if r['k']==k}
        docs.update(block)
    nats=read('native.json')
    signals=read('signals.json')
    assert signals.keys()==nats.keys()
    obj=read('practice.json')['objects']
    assert len(obj)==56 and len(nats)==92 and sum(map(len,nats.values()))==180
    for i,c in x.items():
        k=c['k']
        note=object_note(i,c,obj[i]) if k=='object'else docs[i]
        assert {'cause','a','b','diagnosis','next'}<=note.keys()
        for key in ['cause','a','b','diagnosis','next']:
            assert isinstance(note[key],str) and note[key].strip() and not re.search('bank-[0-9]|[a-f0-9]{32}|<think>|</think>|[\\r\\n]',note[key]),(i,key)
        for key in ['cause','diagnosis','next']:c[key]=neat(note[key])
        for s in 'ab':
            r=c[s];p=r['proof']
            r['path']=neat(note[s]);r['finding']=explain(k,r)
            nt=nats.get(i,{}).get(s)
            assert bool(r['native'])==bool(nt)
            r['detail']=neat(nt)if nt else ''
            r['keywords']=''
            if nt:
                sig=signals[i][s]
                assert bool(sig['close'])==(r['native']['state']=='closed' or 'rejected_suffix_match' in sig)
                if sig['cues']:
                    r['keywords']='按首次出现顺序标记的词类有'+'、'.join(sig['cues'])+'。'
                if 'rejected_suffix_match'in sig:
                    r['keywords']+='未通过原协议，另查结束标记后的文本，'+('匹配但原终答已得分。'if sig['rejected_suffix_match'] else '未获严格匹配。')
                    assert not sig['rejected_suffix_match'] or r['final']=='correct'
            r['decision']=GATES.get(r['gate'],'')
            if 'native_match'in p:
                assert r['decision']
                r['decision']+='。原生末答'+('符合' if p['native_match']else '未通过')+'自动判分。'
        c['unselected']=any(c[s]['proof']['reserve']for s in 'ab')
    return list(x.values())
def export(rows,root=ROOT):
    assert len(rows)==448 and len({r['id']for r in rows})==448
    metrics=read('metrics.json')
    data=dict(cases=rows,metrics=metrics,names=NAMES,states=STATE,status=LABEL)
    file=root/'V7_SWARM_REVIEW.html'
    blob=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026')
    tmpl=(D/'report.html.in').read_text(encoding='utf8')
    assert tmpl.count('@@EVIDENCE@@')==1
    file.write_text(tmpl.replace('@@EVIDENCE@@',blob),encoding='utf8',newline='\n')
    keys=['匿名题号','科目','范围','两轮结果','诊断标签','诊断','待验证的做法','终答同文','同轮漏选','历史终答命中轮数','练习局']
    for seed in ['6101','6102']:
        keys += [seed+' '+x for x in ('快答','终答','终答来源','本轮证据','原生续推','原生决策','判分复核','已知未选命中来源','已留存调用','生成token','耗时ms')]
    path=root/'V7_SWARM_REVIEW.csv'
    with path.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f)
        w.writerow(keys)
        for c in rows:
            k=c['k'];g=c['game']
            game='' if not g else f"双方合计提问 {g['ask']} 次，作答 {g['guesses']} 次，命中 {g['correct']} 次"
            line=[c['id'],NAMES[k],'单次猜测，不计分' if k=='object' else '七科',STATE[c['state']],c['cause'],c['diagnosis'],c['next'],'是' if c['same']else '否','是' if c['unselected']else '否',c['history'].get('count',''),game]
            for s in 'ab':
                r=c[s]
                line.extend([LABEL[r['fast']],LABEL[r['final']],r['last'],r['path'],(r['detail']+r['keywords'])or'无原生段',r['decision'],r['finding'],'、'.join(FIND[n] for n in r['proof']['reserve']),r['n'],r['tokens'],r['ms']])
            assert len(line)==len(keys) and not any(str(v).startswith(('=','+','-','@'))for v in line)
            w.writerow(line)
    print('Verified',len(rows),'paired questions and',sum(bool(c[s]['detail'])for c in rows for s in 'ab'),'native segments.',file.stat().st_size,path.stat().st_size)
if __name__=='__main__':
    assert __debug__
    export(annotate())
