"""Static schema and coverage only, appended to the read-only Dev prelude."""
selected = pairs('code')
assert len(selected) == 56
_, sample, other = selected[0]
def fields(r):
    return sorted(k for k in r if re.fullmatch(r'[a-zA-Z_0-9]{1,45}', k))
print(json.dumps({"row_fields":fields(sample), "diagnostics":fields(sample['diagnostics']),
                  "meta":fields(sample['diagnostics'].get('verify',{}).get('meta',{})),
                  "request_fields":fields(sample['requests'][0]),
                  "event_fields":sorted({e['event'] for _,u,v in selected for row in (u,v)
                                       for e in row['diagnostics'].get('z7',{}).get('events',[])
                                       if re.fullmatch('[a-z_0-9]{1,40}',e['event'])}),
                  "outcomes": [sum(x['final_grade']=='correct' for x in side)
                               for side in zip(*[(a,b) for _,a,b in selected])]}))
