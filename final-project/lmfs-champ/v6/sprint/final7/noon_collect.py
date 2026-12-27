"""Finalize anonymized results after all active full evaluations, irrespective of which one ships."""
from pathlib import Path
import time,datetime,sys,os,hashlib,json
from paired import D,Z,now,F,log
import rank,rollup,atlas_native,native_roll
from native_trials import detailed
os.umask(0o077)
assert __debug__ and D==Path.cwd()
for _ in range(180):
    if all((D/n/'exit').exists() for n in ('z7ymbpick_a','z7ymbfree_b')):break
    if now()>datetime.datetime(2026,12,25,11,45,tzinfo=F):break
    time.sleep(5)
for tag in ['z7ymbpick_a','z7ymbfree_b']:
    if (D/tag/'report.json').is_file() and not(Z/'native'/(tag+'.json')).exists():
        detailed(tag,True)
log('score aggregation')
s=rank.gather();result=rollup.summary(s);rollup.show(result)
for label,obj in [('roundnoon.json',result),('roundnoon_runs.json',s)]:
    with (Z/label).open('x')as stream:json.dump(obj,stream,sort_keys=True,separators=(',',':'))
    print(label,hashlib.sha256((Z/label).read_bytes()).hexdigest(),flush=True)
omit=set()
for prev in ('atlas1','atlas2'):omit.update(json.loads((Z/(prev+'.json')).read_bytes())['runs'])
atlas_native.export('atlas3','roundnoon_runs.json',omit)
native_roll.main('nativeroundnoon')
log('finished')
