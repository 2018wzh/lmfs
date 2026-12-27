"""Cross-check counts and static substitutions on the same fixed Dev outputs."""
from index_cases import *
from zipfile import ZipFile
def validate():
    v=read('observations.json')
    scores=read('metrics.json')
    sig=read('signals.json')
    assert len(sig)==92
    assert len(v)==448 and len({i for i in v if v[i]['k']!='object'})==392
    z=[(i,x['k'],s,x[s])for i,x in v.items() if x['k']!='object'for s in 'ab']
    closed=[(i,k,s,r)for i,k,s,r in z if 'native_match'in r['proof']]
    assert len(closed)==44 and len({i for i,k,s,r in closed if 'native'in r['proof']['reserve']})==6
    assert sum(bool(r['native'].get('forwarded'))for i,k,s,r in z)==164
    assert sum(r['n']for i,k,s,r in z)==4106
    assert sum(r['tokens']for i,k,s,r in z)==195494
    assert sum(r['proof'].get('verified',False)for i,k,s,r in z)==70
    assert sum(r['final']=='review'for i,k,s,r in z)==100
    assert sum(r['final']=='wrong'for i,k,s,r in z)==178
    assert sum(bool(r['proof']['reserve'])for i,k,s,r in z)==39
    assert len({i for i,k,s,r in z if r['proof']['reserve']})==22
    stable={i for i,c in v.items() if c['state']in ('miss','review') and c['k']!='object'}
    hist={i for i in stable if v[i]['history']['count']>0}
    alt={i for i in stable if any(v[i][s]['proof']['reserve']for s in 'ab')}
    assert (len(stable),len(hist),len(alt),len(hist&alt),len(alt-hist),len(stable-alt-hist))==(137,18,20,7,13,106)
    assert Counter(v[i]['k']for i in stable-alt-hist)==dict(math=8,arc=25,code=5,poem=4,picture=17,riddle=26,cast=21)
    flow=Counter()
    for i,k,s,r in z:
        if r['native']:
            u=sig[i][s]
            flow['attempt']+=1
            flow['reopen']+=int(u['restart']>0)
            flow['closed_mark']+=int(u['close']>0)
            flow['length']+=int(u['end']=='length')
            flow['tokens']+=sum(t.get('tokens',0)for t in r['calls'] if t.get('stage','').startswith('native'))
            if 'rejected_suffix_match'in u:
                flow['parsed_out']+=1
                flow['parsed_out_correct']+=int(u['rejected_suffix_match'])
                flow['parsed_out_wins']+=int(u['rejected_suffix_match']and r['final']!='correct')
                flow['parsed_out_losses']+=int(not u['rejected_suffix_match']and r['final']=='correct')
    assert flow==dict(attempt=180,reopen=68,closed_mark=53,length=112,tokens=35362,parsed_out=9,
                      parsed_out_correct=6,parsed_out_wins=0,parsed_out_losses=2)
    result={}
    for label,rule in {
        'math':lambda k,r:k=='math',
        'picture':lambda k,r:k=='picture',
        'all_closed':lambda k,r:True,
        'math_without_support':lambda k,r:r['gate']=='no_executable_support',
        'math_protected':lambda k,r:r['gate']=='keep_verified',
        'picture_noconsensus':lambda k,r:r['gate']=='no_consensus',
        'picture_proposal':lambda k,r:r['gate']=='new_proposal',
    }.items():
        sub=[(i,s,r['final']=='correct',r['proof']['native_match'],pts(k)) for i,k,s,r in closed if rule(k,r)]
        diff=sum(w*(after-before) for _,_,before,after,w in sub)
        result[label]=dict(n=len(sub),unique=len(set(i for i,*_ in sub)),hits=sum(t for _,_,_,t,_ in sub),
            wins=sum(not t and u for _,_,t,u,_ in sub),losses=sum(t and not u for _,_,t,u,_ in sub),
            delta=diff/56,mean=(5850+diff)/56)
    assert result['all_closed']['wins']==11 and result['all_closed']['losses']==6
    assert result['math']['wins']==7 and result['math']['losses']==1
    assert result['picture']['wins']==4 and result['picture']['losses']==5
    assert sum(bool(c.get('game'))for c in v.values())==48
    practice=[c['game']for c in v.values()if c.get('game')and c['k']=='object']
    assert len(practice)==6 and all(g['ask']==g['distinct_asks']==18 and g['guess_turns']==[19,20] and not g['correct']for g in practice)
    assert all(c['history']['main']==[c['a']['final']=='correct',c['b']['final']=='correct']for c in v.values()if c['k']!='object')
    assert all(abs(x['raw']/28-p)<1e-5 for x,p in zip([scores['scores'][s]for s in 'ab'],[103.928571,105]))
    assert sum(c['proof'].get('close_error',False)for _,_,_,c in z)==2
    result['signals']=flow
    dump('counterfactual.json',result)
    print(json.dumps(result,indent=1))
def verify_release():
    pins=(ROOT/'LMFS_V7_V8_SHA256SUMS.txt').read_text('utf-8-sig').splitlines()
    assert len(pins)==7
    for line in pins:
        h,fn=line.strip().split('  ')
        assert sha(ROOT/fn)==h
    with ZipFile(ROOT/'LMFS_V7_FINAL_runtime_evidence.zip')as z:
        for n in ('native_gate.py','native_turn.py','solvers.py','arc_search.py'):
            assert z.read('runtime/harness/'+n)==(F/'native85'/'harness'/n).read_bytes()
    print('Seven V7 handoff checksums intact. Matched four runtime source files.')
if __name__=='__main__':
    assert __debug__
    validate()
    if sys.argv[1:]!=['--analysis-only']:
        verify_release()
