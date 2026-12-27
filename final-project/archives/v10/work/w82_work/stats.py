import json,math,pathlib
r=pathlib.Path('w82')
posts=[float(x.split()[0]) for x in (r/'posts').read_text().splitlines()]
for m in range(3):
 ev,a=json.loads((r/f'game{m}.json').read_text())
 st=a['states']
 assert len(st)==len(ev)
 times=[(x-a['origin'])*1000 for x in posts]
 spans=[(s['ms'],t['ms']) for s,t in zip(st,st[1:]) if s['phase']=='answer' and s['active']=='B']
 buzz=sorted(st[i]['ms']-st[i-1]['ms'] for i,e in enumerate(ev) if e['action']=='buzz' and e['team']=='A')
 print(m,ev[-1]['score'],'buzz',len(buzz),round(buzz[math.ceil(.95*len(buzz))-1],4) if buzz else None,'calls',sum(0<=x<=st[-1]['ms'] for x in times),'opp_windows',len(spans),'opp_calls',sum(l<=x<h for l,h in spans for x in times),'failed',sum(d['status']=='failed' for d in a['deliveries']),'issues',[e['action'] for e in ev if e['action'] in ('timeout','sync_error','no_buzz')])
