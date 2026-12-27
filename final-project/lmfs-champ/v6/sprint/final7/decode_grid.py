"""Deterministic I/O normalization. Preserve invalid rows and the original strict statistics."""
import re,json,statistics,collections
from grade_teacher import D,load,digest,solve,stats
def parse(text):
    body=text.strip()
    fenced=re.fullmatch(r'\x60{3}(?:json)?[ \t]*\r?\n(.+?)\r?\n\x60{3}',body,re.S|re.I)
    if fenced:
        return 'fenced_json',json.loads(fenced[1])
    try:return 'bare_json',json.loads(body)
    except ValueError:
        lines=body.splitlines()
        if len(lines)<2 or any(not v.strip()for v in lines):raise
        return 'array_per_row',[json.loads(line) for line in lines]
def grade():
    out=D/'grid_out.jsonl'
    assert digest(out)=='264c0450264b6b8c1c11e09305e253595b7e17057485532176813c52f106634a'
    ref={r['id']:r for r in load(D/'grids/truth.jsonl')}
    records=[];formats=collections.Counter()
    for r in load(out):
        if r['arm']!='facts':continue
        t=ref[r['id']]
        v=None;raw=None;status='rejected'
        if r.get('finish')=='stop':
            try:
                fmt,raw=parse(r['answer'])
                v=solve(t,raw)
                status='parsed';formats[fmt]+=1
            except (ValueError,TypeError):pass
        records.append(dict(id=r['id'],group=t['group'],kind=t['kind'],exact=raw==t['cells'],status=status,
                    valid=v is not None,hit=v==t['answer'],tokens=r['tokens'],ms=r['wall_ms'],thinking=0))
    assert len(records)==256
    result=dict(scope='Post hoc format normalization, separately from strict decoding. No repairs to cell values, missing data, or natural language.',formats=formats,all=stats(records),
        categories={k:stats([r for r in records if r['kind']==k]) for k in sorted({r['kind']for r in records})})
    print(formats,result['all'])
    (D/'grid_normalized.json').write_text(json.dumps(result,indent=2))
    (D/'grid_normalized_grades.jsonl').write_text(''.join(json.dumps(r)+'\n'for r in records))
if __name__=='__main__':grade()
