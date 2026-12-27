"""Produce a question-level ledger using only the two redacted exports and pre-existing aggregate reports."""
import collections, statistics, csv, json, hashlib, math
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
def read(p):return json.loads((D/p).read_bytes())
def sha(p):return hashlib.sha256((D/p).read_bytes()).hexdigest()
assert sha('dev.json')=='e1c7cdbb77abf002bcb39808a2b5fdd514f9f88b73ce9c29c15c838e29b753fe'
assert sha('practice.json')=='3d8793f95627a35cd5947daa68af03caaeeb41b10f9d9634c19d33a212fcb524'
data=read('dev.json')
live=read('practice.json')
q=data['questions']
runs=data['runs']
assert runs==['mb_tuning2','mb_tuning','shared_retest','mb_shared_4']
profiles=['额外 6101','额外 6102','基础 6101','基础 6102']
title=dict(arc='ARC',picture='看图',poem='诗经',riddle='谜语',math='数学',code='代码',cast='角色',object='猜物')
grades=dict(correct='命中',wrong='未中',review='待审')
def trans(t):
    if t['fast']=='correct' and t['final']!='correct':return '改错'
    if t['fast']!='correct' and t['final']=='correct':return '改对'
    return '改答同判' if t['changed'] else '原答'
def pair(m):return '·'.join(str(x) for x in m)
def seq(t):
    stages=t['stages']
    return '、'.join(f'{name}×{stages[stage]}' for stage,name in [('fast','首轮'),('repair','后续生成'),('branch','分支'),('calc','计算'),('score','选项评分'),('continuation','续写评分')] if stage in stages)
def reason(k,t):
    a=t.get('verify_decision')
    if k=='cast':
        why={'off':'基础三序','protected':'保留三序结果','confirmed':'追加确认原首选','unconfirmed':'追加未通过，保留三序首选'}[a]
        return f"固定两格，三序首选票型 {pair(t['top_votes'])}，前二差 {t['margin']:.3f}。"+(f"反序有效 {t['alt']['valid_orders']} 次，" if t['alt']['valid_orders'] else '')+why+'。'
    if k=='code':
        choices={'budget_exhausted':'预算耗尽','keep_c0_protected':'原解保护','pass_set_regression':'候选丢失原先通过的测试','best_is_c0':'原解排名第一','discriminating_tests_2':'新解多通过 2 条区分测试','discriminating_tests_3':'新解多通过 3 条区分测试'}
        why=choices[t['replace_reason']]
        s='首答' if t['source']=='code_fast' else t['source'].split('_')[-1]
        return f"6 路程序，去重后记录 {t['candidates_count']} 个候选，合规 {t['valid_candidates']} 个。采用 {sum(t['test_count'].values())} 条测试，形成 {len(t['cluster_sizes'])} 个行为簇。{why}，提交{s}。"
    if k=='math':
        n=len(t['clusters'])
        vote='∶'.join(str(x['asts'])+('〔与首答同簇〕' if x['fast'] else '') for x in t['clusters'])
        spec={'fast_plus_multi_calc_agree':'首答与程序同簇，选簇代表','multi_calc_consensus':'多程序达成共识','calc_majority':'程序多数票','high_disagreement_keep_fast':'程序分歧过大，保留首答','fast_fallback_no_calc':'无入簇程序，保留首答','single_calc:accept_verified_calc':'采用单个通过检查的计算值','single_calc:agree_boost':'单程序与首答相符','split_1_1_top':'两个单票簇并列，保留首答' if t['source']=='math_fast' else '并列候选排序'}
        lead=f"4 路程序，{n} 个数值簇"+(f"（按不同语法树计票，{vote}）" if n else '')+'。'
        return lead+spec[a]+'。'
    if k=='arc':
        family={'d4_fliph':'水平翻转','d4_rot90':'旋转 90°','d4_rot270':'旋转 270°','mirror_h':'横向镜像','mirror_hv':'双向镜像','v6_relation.local':'局部关系','color_remap':'颜色映射','v6.wrap':'环绕移动','v6.extract':'抽取对象','v6_extra.lines':'组合线条','v6.source':'源图案','v6.mask':'掩膜','v6.paint':'着色','v6_extra.repeat':'重复排列','v6_extra.line':'直线','crop_non_mode':'裁去主色背景','crop_non_mode+color_remap':'裁切和颜色映射'}
        if t['source']=='arc_cpu_solver':
            r=t.get('rule_family','')
            return f"先生成网格，CPU 规则通过示例，采用{family.get(r,r)}。"
        gen=t['gen']-1
        if 'votes'in t:
            return f"首答后记录 {gen} 次生成。旋转或镜像还原后 {t['valid_votes']} 张有效票，分布 {pair(t['votes'])}，采用最高票网格。"
        return f"首答后记录 {gen} 次生成。未见胜出的程序或变换投票，保留快答。"
    if k=='poem':
        label=f"补 {t['gaps']} 字。"
        if not t['proposal']:return label+'仅记录首答，直接定稿。'
        why={'anchor_and_title':'锚点与篇名一致','first_valid':'选首个合法解','score':'按双向续写分数选解'}[a]
        names={'direct':'首答','anchor0':'锚点一','anchor1':'锚点二','title0':'篇名一','title1':'篇名二','forward2':'正向补写'}
        support='、'.join(names.get(o,o) for o in t['selected_origins'])
        return label+f"{t['options']} 个合法候选，{why}。支持来源有{support or '未记录'}。"
    if k=='picture':
        if a=='same':return '首答与另一次生成相同，保留原答。'
        margins='、'.join(f"{i:+.3f}"for i in t['swaps'])
        return f"两次生成不同，换序后备选领先幅度为 {margins}。"+('两次均达 0.20，换答。' if a=='replace' else '未同时达 0.20，保留首答。')
    if k=='riddle':
        if not t['proposal']:return '直接生成短答，未启用备选复核。'
        if not t.get('conflict'):return '生成短答并再提一次，未产生可比较的不同候选。'
        return f"出现不同候选，双序中较小领先幅度 {t['margin']:+.3f}。"+('通过 0.25 门槛，换答。' if a=='swap_agree' else '未通过 0.25 门槛，保留首答。')
    return f"静态候选诊断，仅返回 {t['options']} 个不同名称。"+('首位命中。' if t['final']=='correct' else '首位未中，前五命中。' if t['top5'] else '候选均未命中。')
def detail(k,t):
    if k=='math':
        shapes={'matrix':'矩阵','loop':'循环','arith':'运算','branch':'分支','other':'其他','parse_failed':'不可解析','empty':'无内容'}
        ast=['+'.join(shapes[v]for v in a.split('+'))for a in t['ast_shape']]
        return '四路代码结构为'+'、'.join(ast)+'。入簇分支按簇排列为 '+(' / '.join('+'.join(p['members'])for p in t['clusters']) or '无')+'。'
    if k=='poem' and t['proposal']:
        name_count=sum(a.get('distinct_names',0)for a in t['attempts'])
        asks=sum(a.get('anchor_queries',0)for a in t['attempts'])
        return f"锚点查询 {asks} 次，解析出 {name_count} 个不同篇名。"
    if k=='code':
        return f"重复语法树 {t['checks'].get('duplicate_asts',0)} 份。测试分层 Gold / Silver / Bronze 为 "+' / '.join(str(t['test_count'].get(a,0)) for a in ('gold','silver','bronze'))+'。'
    if k=='cast':return f"首选分数 {t['confidence']:.3f}，三序有 {t['agreement_3way']} 路支持最终首选。"
    if k=='arc' and t['source']=='arc_cpu_solver' and t.get('candidates_checked'):return f"记录检查了 {t['candidates_checked']} 个候选。"
    if k=='object':return '这是单次列举候选，未进行 20 轮交互。'
    return ''
def summary(row):
    vs=list(row['runs'].values())
    fr=sum(t['final']=='correct' for t in vs)
    stable=len({t['eq_final']for t in vs})==1
    u=sum(t['final']=='review' for t in vs)
    rescued=sum(trans(t)=='改对' for t in vs)
    lost=sum(trans(t)=='改错' for t in vs)
    sub='四轮同文' if stable else '终答有变化'
    if u==4:s='四轮待审'
    elif fr==4:s='四轮命中'
    elif not fr:s='四轮未中'
    else:s=f'四轮命中 {fr} 次'
    s+='，'+sub
    if rescued:s+=f'，改对 {rescued} 次'
    if lost:s+=f'，改错 {lost} 次'
    return s
def check():
    assert len(q)==448 and len(set(i[:-3] for i in q))==28
    report=read('../gen2_matrix_6.json')['runs']
    digest={}
    for n in runs:
        ref=report[n]; allr=[x['runs'][n] for x in q.values()]
        assert len(allr)==448 and all(list(x['runs'])==runs for x in q.values())
        assert ref['recipe']['seed']==data['evidence'][n]['seed']
        for x in allr:
            assert x['gen']==len(x['lengths'])==len(x['limits'])
            assert sum(x['stages'].values())==x['n'] and sum(x['lengths'])==x['tokens']
        totals={}
        for k in title:
            xs=[z['runs'][n] for z in q.values() if z['kind']==k]
            assert len(xs)==56
            v=dict(fast=sum(t['fast']=='correct'for t in xs),correct=sum(t['final']=='correct' for t in xs),
                  review=sum(t['final']=='review' for t in xs),changes=sum(t['changed'] for t in xs),
                  rescued=sum(trans(t)=='改对'for t in xs),lost=sum(trans(t)=='改错'for t in xs),
                  calls=sum(t['n'] for t in xs),text=sum(t['gen'] for t in xs),tokens=sum(t['tokens'] for t in xs),
                  cut=sum(t['cut'] for t in xs),delimiters=sum(t['explicit'] for t in xs))
            totals[k]=v
            if k=='object':continue
            z=ref['by_kind'][k]
            assert [v[a] for a in ['fast','correct','review','rescued','lost','calls','tokens']]==[z[a] for a in ['fast_correct','final_correct','review','rescued','regressed','requests','token_count']],(n,k)
        for b,score in ref['by_bank'].items():
            actual=sum(15 if r['kind'] in ('code','cast')else 10 for i,r in q.items() if i[:-3]==b and r['kind']!='object' and r['runs'][n]['final']=='correct')
            assert actual==score,(b,actual,score)
        digest[n]=totals
    for tag,d in live.items():
        meta=read('../'+tag+'_trace.json')
        assert len(d['cards'])==48
        z=[x for e in d['cards'].values() for x in e['agents'].values()]
        assert sum(x['calls'] for x in z)==meta['events']['model_end']
        assert sum(x['gen'] for x in z)==meta['events']['visible_outputs']
        assert sum(len(x['actions']) for x in z)==meta['events']['submissions_with_decision']
        for i,e in d['cards'].items():
            assert q[i]['kind']==e['kind'] and set(e['agents'])=={'A','B'}
            assert sum(len(x['actions']) for x in e['agents'].values())==sum(e['counts'].get(k,0)for k in ('answer','ask'))
    return digest
def eng(x):return '、'.join(x) if x else '无'
def common(y):
    k=y['kind'];r=list(y['runs'].values());hit=sum(t['final']=='correct' for t in r)
    if k=='object':
        if all(t['final']=='correct' for t in r):return '四轮均将命中项列在首位。不能据此外推对手先猜时的结果。'
        if any(t['top5']for t in r):return '候选中有命中项，但没有排到首位。此处只观察到列表排序。'
        return '四轮的已列候选都没有命中。'+('每轮仅记录 1 个不同名称。' if max(t['options'] for t in r)==1 else '不能据此判断交互提问后的表现。')
    if any(trans(t)=='改错'for t in r):
        return '首答曾命中，复核后失分。' + ('四轮均被同一类型的程序共识覆盖，优先检查共同误读。' if all(trans(t)=='改错'for t in r) else '两种子结果有差异，先查数值聚类和代表值选择。')
    if k=='picture' and hit==0:return '两次生成相同，换序没有不同答案可选。按待审处理。' if all(t['verify_decision']=='same' for t in r) else '备选和首答不同。只有送评答案有判分，备选的语义正确性不能从分差推出。'
    if k=='riddle' and not hit:return '额外版出现不同候选但未达改选阈值。未选项没有独立判分。' if any(t['conflict']for t in r[:2]) else '额外版的第二次生成也没有形成可比较的不同候选。仍须语义复核。'
    if k=='arc' and not hit:
        if any(t['source']=='arc_cpu_solver'for t in r):return '符合示例的规则在该测试格没有得分。增加示例约束检查优先于加票。'
        if any(t.get('votes') for t in r):return '至少一轮采用了还原投票，但四轮均未中。多数票仍可能共享一个错误变换。'
        return '终答一直来自快答。没有记录到可胜出的程序或投票结果，无法据此断定每条备选都错。'
    if k=='math' and not hit:
        if any(t['cut'] for t in r):return '至少一轮有程序触及上限。应把截断与读图、求值错误分开，单凭截断不能定位原因。'
        if any(t['source']=='math_fast' for t in r):return '未观察到截断，至少一轮因缺少有效共识而回到快答。检查数值簇和程序覆盖。'
        return '没有长度截断。复核给出的高分候选仍未中，优先核对读图依据和运算约束。'
    if k=='cast' and not hit:return ('三序一致但四轮均未中。追加复核的分歧条件不会触发。' if all(not t['disagreement'] for t in r) else '三序存在分歧，追加反序后也没有改正。没有证据支持仅增加顺序数就能解决。')
    if k=='code' and not hit:
        if any(t['replace_reason']=='budget_exhausted'for t in r):return '至少一次复核预算耗尽，先检查候选生成与测试是否能在同一预算内完成。'
        if any(t['cut']for t in r):return '存在触顶分支。检查完整性和可执行性，当前记录不能证明加长必然改对。'
        return '程序或自测排序仍未找到得分解。缺少全部未选程序的独立判分，生成与排序责任未分。'
    if k=='poem' and not hit:return '没有一轮形成两个合法候选供排序，先检查片段、篇名与回忆对齐覆盖。'
    if 0<hit<4:
        return '四轮结果不一致。对照同一种子的两版，再对照同一版两轮，不能将差异全部归给单个开关。'
    if all(trans(t)=='改对'for t in r):return '四轮快答均未得分，四轮复核都救回。应优先保留这条验证路径。'
    if any(trans(t)=='改对'for t in r):return '复核至少一次补回失分，四轮终答均得分。'
    if any(t['changed'] for t in r):return '终答曾与首答不同，判分保持命中。这里的换答没有产生增量。'
    return '四轮首答均已得分，终答保持。现有结果不支持为这一项继续加长。'
def action_log(row):
    k=row['kind'];v=row['agents'];m=row['counts']
    ans=[(team,t)for team,z in v.items()for t in z['actions']if t['action']=='answer']
    turns=sorted(t['turn'] for _,t in ans)
    answer='，'.join(team+' '+t['source'] for team,t in ans)
    if k=='object':
        return f"提问 {m.get('ask',0)} 次，猜测 {len(ans)} 次，猜测回合 {pair(turns)}，判对 {m.get('correct',0)} 次。"
    return f"提交 {len(ans)} 次，判对 {m.get('correct',0)} 次，判错 {m.get('wrong',0)} 次。"+( ('重复先前错答。' if row['repeat_wrong'] else '补答已换内容。') if len(ans)==2 else '')+answer
def public(k,x):
    how='，'.join(f"{s}×{n}" for s,n in x['ops'].items())
    p=f"{x['calls']} 次记录（{how or '无调用'}），可见输出 {x['tokens']} token，候选事件 {x['recorded']} 次，检查 {x['checks']} 次，求助 {x['help']} 次，选格 {x['pick']} 次，排除事件 {x['exclusions']} 次。"
    if x['math_status']:p+='程序状态为'+eng([s+'×'+str(n) for s,n in x['math_status'].items()])+'。'
    if x['fact_path']:p+='读图检查为'+eng([r+'，实际读图 '+str(n)+' 次'for r,n in x['fact_path']])+'。'
    p+=f"请求阶段分为预读 {x['phase_requests'].get('preview',0)} 次、作答 {x['phase_requests'].get('answer',0)} 次。"
    if x['rank_events']:
        p+='排序依据为'+eng([('预读' if e['phase']=='preview' else '作答')+' '+e['reason']+('（可重试）' if e['retryable'] else '') for e in x['rank_events']])+'。'
    if not x['actions']:p+='该侧没有提交问答。'
    elif k=='object':p+='提问 '+str(sum(y['action']=='ask' for y in x['actions']))+' 次，猜测回合 '+(pair([y['turn'] for y in x['actions'] if y['action']=='answer']) or '无')+'。'
    else:p+='提交来源为'+eng([y['source']for y in x['actions']])+'。'
    return p
def write():
    digest=check()
    (D/'summary.json').write_bytes(json.dumps(digest,indent=2).encode('utf8'))
    out=D/'by_kind';out.mkdir(exist_ok=True)
    lines=[];entries=[];compact_data=[]
    pk=['sprint_best','sprint_mb4']
    groups={'sprint_best':'额外','sprint_mb4':'基础'}
    for k,display in title.items():
        md=[f'# {display}逐题记录','',f'[返回总表](../../../../../V7_AUDIT.md) · [题型分析](../{k}.md)','',
           '每个题号下依次列出两种配置、两组种子。阶段耗时从题目开始算起。长度按记录顺序列出每次可见生成的实际 token 和上限，使用量不包含打分调用。表内的“原答”按文字完全相同判断。','',
           '命中、未中、待审分别对应离线判分的 correct、wrong、review。待审暂不计分。实际练习包含抢答和继承提示，按套号、题号和题型对齐，只在有日志时附上。','']
        if k=='object':md+=['猜物仅作旁路诊断，单次列候选与正式 20 问分开，均不加入七科。','']
        for i,y in q.items():
            if k!=y['kind']:continue
            desc=summary(y);why=common(y)
            md+=['## '+i,'',f'**{desc}。** {why}','','| 版本与种子 | 首答 → 终答 | 结果 | 调用记录 | 首答 → 最终 ms | 可见生成 token | 截断 |','|---|---|---|---:|---:|---:|---:|']
            seqs=[];brief=[]
            for label,tag in zip(profiles,runs):
                t=y['runs'][tag];steps=seq(t)
                gradestr=grades[t['fast']]+' → '+grades[t['final']]
                change=trans(t)
                dec=reason(k,t);extra=detail(k,t)
                lengths='、'.join(f'{u}/{v}'for u,v in zip(t['lengths'],t['limits'])) or '仅打分'
                md+=[f"| {label} | {gradestr} | {change} | {t['n']} | {t['first_ms']} → {t['ms']} | {t['tokens']} | {t['cut']} |"]
                seqs.append(f"**{label}**　{steps}。{dec}{extra}记录来源为 `{t['source']}`。生成长度为 {lengths}。")
                lines.append([i,display,label,tag,grades[t['fast']],grades[t['final']],change,t['first_ms'],t['ms'],t['n'],t['gen'],t['tokens'],t['cut'],steps,dec,extra,t['first'],t['source'],('生成 '+lengths if t['gen'] else lengths),chr(65+t['eq_final']),desc,why])
                brief.append([gradestr,change,t['first_ms'],t['ms'],t['n'],t['tokens'],t['cut'],steps,dec])
            md+=['']+sum(([x,'']for x in seqs),[])
            for label in pk:
                e=live[label]['cards'].get(i)
                if not e:continue
                ev=action_log(e)
                z=[public(k,e['agents'][a])for a in ('A','B')]
                md+=['**'+groups[label]+'版练习**　'+ev,'','- A 方　'+z[0],'- B 方　'+z[1],'']
                entries.append([i,display,groups[label],ev,*z])
            compact_data.append([i,display,desc,why,brief])
        (out/(k+'.md')).write_bytes(('\n'.join(md)+'\n').encode('utf8'))
    assert len(lines)==1792 and len(entries)==96 and len(compact_data)==448
    for file,head,body in [('decisions.csv','题号 题型 版本及种子 运行标签 快答判分 终答判分 实际改答 快答毫秒 最终毫秒 记录条数 可见生成数 可见token 截断数 已记录的步骤 复核依据 细节 快答来源 最终来源 实际长度与上限 同题终答等值组 四轮稳定性 复盘要点',lines),('matches.csv','题号 题型 版本 双方记录 A方 B方',entries)]:
        with (D/file).open('w',encoding='utf-8-sig',newline='')as f:
            w=csv.writer(f)
            w.writerow(head.split())
            for row in body:
                assert len(row)==len(head.split())
                assert not any(str(x).startswith(('=','-','@','+'))for x in row)
                w.writerow(row)
    print(len(q),len(lines),len(entries),sum(sum(x['delimiters']for x in r.values())for r in digest.values()))
    return compact_data
if __name__=='__main__':write()
