"""Validate already extracted counters. No prompts, reference values, scripts or model calls."""
import collections,statistics,json,csv,hashlib,random
from pathlib import Path
from cross_runs import D,dev,tags,q,ids,kinds,points,score,packet,pairs,rep,rows,load,never
from collections import Counter
def process():
    reserve=load('reserve_audit.json')
    parts={}; fasts={}; replay={}
    for file,prefix in [('gen2_matrix_6',''),('l40_matrix_5','L-')]:
        bits=load(file+'_bits.json')
        deltas=load(file+'_replay.json')
        assert deltas.keys()==bits.keys()
        for n,b in bits.items():
            f=prefix+n; replay[f]=deltas[n]['deltas']
            fasts[f]={i for i,v in zip(ids,b['fast'])if v=='1'}
    assert len(rows)==len(replay)==35
    pool={}
    for n in tags:
        counts={};w=reserve['runs'][n]
        for k,value in w.items():
            baseline=rows[n]&kinds[k]
            fq=fasts[n]&kinds[k]
            assert len(baseline)==value['final'] and len(fq)==value['fast']
            assert len(fq|baseline)==value['final_or_fast'] and value['items']==56
            counts[k]={'hits':len(baseline),'missed_fast':len(fq-baseline),'verified_unused':value['any_verified']-len(fq|baseline)}
        pool[n]=dict(values=counts,contribution=sum((c['missed_fast']+c['verified_unused'])*points[k]/28 for k,c in counts.items()))
    effects={}
    for gate in ('round_probe','arc','cast'):
        idx=Counter();inc=Counter();active=Counter()
        def steps(names):
            return Counter(status for n in names for kind,status in replay[n].values()if kind==gate)
        byrun={}
        for n,z in replay.items():
            byrun[n]=steps([n])
            for i,(t,status) in z.items():
                if t!=gate:continue
                assert q[i]['kind']==('math' if gate=='round_probe' else gate)
                assert status in ('gain','loss','same')
                assert status!='gain' or i not in rows[n]
                assert status!='loss' or i in rows[n]
                idx[i]+=1;inc[i]+=int(status=='gain')-int(status=='loss')
        effects[gate]=dict(current={n:byrun[n]for n in tags},all=steps(rows),active=len([n for n in rows if byrun[n]]),
            alt=steps([n for n in rows if n not in tags]),ids=len(idx),gain_ids=[k for k,v in inc.items() if v>0],loss_ids=[k for k,v in inc.items() if v<0])
    donor=[]
    for x,y in pairs:
        strata={}
        for k in kinds:
            improve=(rows[y]-rows[x])&kinds[k]
            regress=(rows[x]-rows[y])&kinds[k]
            strata[k]=dict(gain=len(improve),donor_fast=len(improve&fasts[y]),donor_verify=len(improve-fasts[y]),loss=len(regress))
        donor.append(dict(pair=[x,y],per_kind=strata))
    def changes(label,allowed):
        delta=[]; out={}
        for t in tags:
            net={}
            for i,(cat,stat) in replay[t].items():
                if cat not in allowed:continue
                net[i]=points[q[i]['kind']]*(int(stat=='gain')-int(stat=='loss'))
            out[t]=dict(raw=sum(net.values()),per_bank=sum(net.values())/28,n_change=len(net),loss=sum(v<0 for v in net.values()),gain=sum(v>0 for v in net.values()))
            if t in tags[:2]:delta.append(net)
        banks=sorted({i[:-3]for i in ids})
        v=[statistics.mean(sum(value for i,value in d.items()if i[:-3]==b) for d in delta)for b in banks]
        rng=random.Random(1225);bs=sorted(statistics.mean(rng.choices(v,k=28))for _ in range(10000))
        return dict(label=label,runs=out,n_donor_banks=sum(x>0 for x in v),mean_best=statistics.mean(v),cluster95_descriptive=[bs[249],bs[9749]])
    combined=[changes('arc + near_integer_diagnostic',['arc','round_probe']),changes('all_with_cast',['arc','round_probe','cast'])]
    for n in tags:
        assert effects['arc']['current'][n]=={'gain':2,'same':1}
        assert effects['cast']['current'][n]=={'gain':1,'same':1}
        assert effects['round_probe']['current'][n]=={'gain':(2 if n=='mb_shared_4' else 1)}
    for k in ('picture','poem'):
        for pair in donor:
            g=pair['per_kind'][k]
            assert (g['gain'],g['donor_fast'],g['donor_verify'],g['loss'])==((9,8,1,1) if k=='picture' else (4,3,1,2))
    for n,changeset in replay.items():
        if n in tags: continue
        for cat in ('arc','round_probe'):
            assert all(state!='loss'for gate,state in changeset.values() if gate==cat)
    for n in tags:
        bounds=pool[n]
        bounds['observed_first_final_reserve_only']=score(rows[n])+bounds['contribution']
        assert rows[n] <= set(ids)
    for n in tags:
        tally=reserve['runs'][n]['math']
        assert tally['miss_support_1']==tally['lost_other_cluster']
    sources=Counter(q[i]['kind']for i in sorted(never))
    union35=set.union(*rows.values())
    print('Verified',len(ids),'primary IDs x',len(rows),'historical runs')
    for k,v in effects.items():print(k,v['all'],v['ids'],v['active'])
    print('gates combined',[(x['mean_best'],x['cluster95_descriptive'])for x in combined])
    print('retrospective composite',[(t,score(rows[t])+pool[t]['contribution']) for t in tags])
    out=dict(note='Post-hoc signals only. Same frozen Dev 28, 35 saved runs, four delivery settings. Not new scores. No input to solver.',effects=effects,combinations=combined,candidates=pool,donor=donor,stable_by_kind=sources,steady_misses_across_all=packet(set(ids)-union35))
    (D/'offline_results.json').write_bytes(json.dumps(out,indent=2,sort_keys=True).encode('utf8'))
    with (D/'trajectory_review.csv').open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.writer(f);w.writerow(['匿名题号','科目','四轮首答得分次数','四轮终答得分次数','四轮待审次数','四轮触顶分支','四轮首答被改错次数','四轮改对次数','终答不同文本数','35 份历史记录均未得分','P305T 四组稳定互补','观测与证据类型','状态'])
        subjects=dict(arc='ARC',cast='角色',code='代码',picture='看图',riddle='谜语',math='数学',poem='诗经')
        for i in ids:
            k=q[i]['kind']; v=[q[i]['runs'][n]for n in tags]
            nfast=sum(i in fasts[z] for z in tags);ngood=sum(i in rows[z]for z in tags)
            u=sum(t['final']=='review'for t in v)
            trunc=sum(t['cut']for t in v)
            loss=sum(i in fasts[z]-rows[z] for z in tags)
            gain=sum(i in rows[z]-fasts[z] for z in tags)
            spread=len({t['eq_final'] for t in v})
            previous=i in never and all(i in rows[b] for a,b in pairs)
            a=[]
            if i in reserve['exceptions'].get(k,{}):
                ex=list(reserve['exceptions'][k][i].values())
                if k=='math':
                    if any(x['lost_cluster'] for x in ex):a.append('已记录的其他簇含可得分数值')
                    if any(x['rescued_exact']for x in ex):a.append('近整数尾差诊断可恢复')
                elif k=='arc':a.append('未选票中有命中网格' if 'logged_losing_vote'in ex else '方向未知，未确认可选')
                elif k=='code':a.append('同题其他轮已得分文本')
                else:a.append('未选异文符合严格匹配')
            for g,l in [('arc','输出颜色筛选'),('cast','原三序多数票')]:
                if any(replay[z].get(i,[None])[0]==g for z in tags):
                    a.append(l+('有改对'if any(replay[z].get(i,[None,None])[1]=='gain'for z in tags)else '改后仍失分'))
            if i in never and not a:a.append('尚无已验证的改选依据')
            if not a:a.append('查看分科审查和逐题表')
            state='四轮命中' if ngood==4 else '有得分波动' if ngood else '四轮待审' if u==4 else '四轮未中'
            w.writerow([i,subjects[k],nfast,ngood,u,trunc,loss,gain,spread,int(i not in union35),int(previous),' / '.join(a),state])
    assert len(list(csv.DictReader((D/'trajectory_review.csv').open(encoding='utf-8-sig'))))==392
    return out
if __name__=='__main__':process()
