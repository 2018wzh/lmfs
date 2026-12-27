"""Summarize full or partial exports from the supplied LMFS starter. Read-only."""
import sys,csv,json,collections
from pathlib import Path
def summarize(log):
    qs=log['questions'];events=log['events'];old=dict(A=0,B=0);rows=[]
    for i,q in enumerate(qs,1):
        es=[e for e in events if e['number']==i]
        if not es:continue
        now=es[-1]['score']
        def team(a):return next((e.get('team') for e in es if e['action']==a),'')
        def ct(a,t=None):return sum(e['action']==a and (not t or e.get('team')==t) for e in es)
        row=dict(n=i,kind=q['kind'],first=team('buzz'),winner=team('correct'),no_buzz=ct('no_buzz'))
        for side in 'AB':
            row[side+'_net']=now[side]-old[side]
            for a in ['help','wrong','timeout','pick']:row[side+'_'+a]=ct(a,side)
        row['object_turns']=max((e.get('turn',0) for e in es),default=0) if q['kind']=='object' else ''
        row['object_unresolved']=int(any(e.get('unresolved') for e in es))
        rows.append(row);old=now
    return rows
def main():
    if len(sys.argv)<2:sys.exit('python report.py match.json [match2.json ...]')
    for f in sys.argv[1:]:
        p=Path(f);log=json.loads(p.read_text(encoding='utf-8-sig'))
        rows=summarize(log)
        if not rows:print(p.name,'没有可汇总的题目');continue
        dest=p.with_suffix('.summary.csv')
        with dest.open('w',encoding='utf-8-sig',newline='') as out:
            w=csv.DictWriter(out,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
        print(p.name,log.get('phase'),log.get('score'),'->',dest)
        for k in dict.fromkeys(r['kind'] for r in rows):
            a=[r for r in rows if r['kind']==k]
            print(k, ' | '.join(s+' 净分 '+str(sum(r[s+'_net'] for r in a))+' 判对 '+str(sum(r['winner']==s for r in a))+' 超时 '+str(sum(r[s+'_timeout'] for r in a)) for s in 'AB'))
if __name__=='__main__':main()
