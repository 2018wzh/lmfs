from pathlib import Path
import json
data={}
for key,base in zip("arc0 repair tta both math0 calc code0 debug".split(),"arc0 arc0 arc0 arc0 math0 math0 code0 code0".split()):
    p=Path(key)
    if not (p/"stats").exists(): continue
    a=json.loads((p/"details.json").read_text())
    s=json.loads((p/"stats").read_text())
    assert len(a)==len(set(s["ids"]))==56 and all(x["kind"]==base[:-1] for x in a)
    data[key]=s
    b=data[base]
    assert s["ids"]==b["ids"] and not s["errors"]
    w=set(s["wins"])
    v=set(b["wins"])
    assert len(w)==s["score"] and s["timeout"]==sum("TIMEOUT" in x["error_tags"] for x in a)
    print(key,len(w),len(w)-len(v),len(w-v),len(v-w),s["p95"],s["empty"],s["timeout"],"-" if key==base else "KEEP" if len(w)>len(v) and not (s["empty"] or s["timeout"]) else "DROP")
