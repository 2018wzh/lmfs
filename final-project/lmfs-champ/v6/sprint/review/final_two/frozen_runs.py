"""Collect anonymous correct/incorrect bits only, given a fixed list of existing Dev jobs on STDIN."""
from pathlib import Path
import hashlib,json,sys,zlib,base64,re
from collections import Counter
def extract(approved):
    result={}
    for tag in approved:
        assert re.fullmatch('[a-z0-9_]{2,48}',tag)
        d=Path(tag)
        s=json.loads((d/'report.json').read_text())
        assert s['recipe']['tag']==tag and (d/'exit').read_text().startswith('done 0 ')
        a=s['summary']
        assert a['total']==448 and a['independent_total']==392 and a['snapshot']=='local_bank_sha256' and not any(a[k] for k in ('calib_requests','locked_holdout_requests'))
        raw=(d/'dev28/dev_v41_details.jsonl').read_bytes()
        x=sorted([r for r in map(json.loads,raw.splitlines()) if r['kind']!='object'],key=lambda r:r['id'])
        assert len(x)==392 and hashlib.sha256('\n'.join(r['id']+r['kind']for r in x).encode()).hexdigest()=='ceaa4cc85bc2d60a3ec656d849a4abb4ba5e0d01bb53d8504c2e6615e95b6926'
        for kind in s['by_kind']:
            assert sum(r['final_grade']=='correct' for r in x if r['kind']==kind)==s['by_kind'][kind]['final_correct']
        result[tag]={k:''.join('1'if r[k+'_grade']=='correct'else '0'for r in x) for k in ('fast','final')}
    return base64.b64encode(zlib.compress(json.dumps(result).encode(),9)).decode()
if __name__=='__main__':print(extract(sys.argv[1:]))
