"""Vote and crop controls paired by the same observed tile set. All frames are training-side."""
from role_gate import *
def run():
    ref={r['id']:r for r in json.loads((ROOT/'metadata.json').read_text('utf8'))}
    s={(r['id'],r['tiles'],r['shift']):r for f in ('rollouts','second_view') for r in read(ROOT/(f+'.jsonl')) if not r.get('error')}
    c=Counter()
    for (key,tiles,seq),item in s.items():
        if len(tiles)!=2 or seq:continue
        pair=[s[key,tiles,i]['lp'] for i in (0,1)]
        prior=[s[key,'',i]['lp'] for i in (0,1)]
        if not all(set(x)==set(LETTERS) for x in pair+prior):continue
        correct=ref[key]['candidates'].index(ref[key]['name'])
        choices=[]
        for scale in [0.,.25]:
            scores=[sum(pair[i][LETTERS[ORDERS[i].index(str(j+1))]]-scale*prior[i][LETTERS[ORDERS[i].index(str(j+1))]] for i in (0,1)) for j in range(9)]
            choices.append(scores.index(max(scores))==correct)
        c['both' if all(choices) else 'prior_only' if choices[1] else 'raw_only' if choices[0] else 'none']+=1
    data=read(ROOT/'cropped.jsonl')
    assert len(data)==880
    z={}
    for layout in ('+append','-append'):
        counts=Counter()
        for row in data:
            if row['layout']!=layout or row['shift'] or row.get('error'):continue
            gold=ref[row['id']]['candidates'].index(ref[row['id']]['name'])
            old=canonical(s[row['id'],row['tiles'],0])==gold
            new=canonical(row)==gold
            counts['n']+=1
            counts['original']+=int(old);counts['crop']+=int(new)
            counts['gained']+=int(new and not old);counts['lost']+=int(old and not new)
        z[layout]=counts
    results={'logprob_2_orders':c,'zoom_first_order':z}
    print(results)
    (ROOT/'visual_report.json').write_text(json.dumps(results,indent=2)+'\n','utf8')
if __name__=='__main__':run()
