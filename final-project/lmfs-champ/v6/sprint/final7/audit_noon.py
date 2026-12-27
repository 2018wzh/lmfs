"""Recompute the release evidence from the offline, redacted Dev ledger only."""
from pathlib import Path
import collections as c, gzip, hashlib, json, statistics
Z=Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
load=lambda p:json.loads((Z/p).read_bytes())
good=lambda q:q["final"]=="correct"
points=lambda k:15 if k in ("cast","code") else 10
def audit():
    idx=load("roundnoon_runs.json")
    agg=load("roundnoon.json")
    assert sha(json.dumps(idx,sort_keys=True).encode())==agg["snapshot"]
    runs=idx["runs"]
    main=["z7ymbpick_a","z7ymbpick_b"]
    base=["mb_tuning2","mb_tuning"]
    focus=set(main+base+["vh71_a","vh71_b","z7ezoom_a","z7ezoom_b"])
    sets=c.defaultdict(set)
    scores=c.Counter()
    kinds={}; correct=c.defaultdict(set); view={t:{} for t in focus}
    totals=c.Counter();seen=set()
    for p in ("atlas1","atlas2","atlas3"):
        obj=load(p+".json")
        f=Z/obj["file"]
        assert sha(f.read_bytes())==obj["sha"] and not seen.intersection(obj["runs"])
        seen.update(obj["runs"])
        m=c.Counter()
        with gzip.open(f,"rb") as g:
            for buf in g:
                q=json.loads(buf)
                tag=q["run"];uid=q["id"];kind=q["kind"]
                assert tag in obj["runs"] and uid not in sets[tag] and kinds.setdefault(uid,kind)==kind
                sets[tag].add(uid)
                if good(q):
                    correct[tag].add(uid)
                    scores[tag]+=points(kind)
                if tag in focus:view[tag][uid]=q
                m.update(rows=1,instrumented=int(q["observed"]),dropped=q["dropped"] or 0,requests=q["calls_total"],tokens=q["tokens_total"])
        assert m==c.Counter(obj["summary"]);totals.update(m)
    assert seen==sets.keys()==runs.keys() and len(runs)==189 and len(kinds)==392
    for tag,s in sets.items():
        assert s==kinds.keys() and abs(scores[tag]/28-runs[tag]["score"])<1e-8
    stable=correct[base[0]]&correct[base[1]]
    guard=stable-(correct["vh71_a"]&correct["vh71_b"])
    assert len(stable)==244 and len(guard)==4 and {kinds[u] for u in guard}=={"math"}
    assert all(stable<=correct[t] for t in main)
    assert sum(len(guard-correct[t]) for t in ("vh71_a","vh71_b"))==5
    last=correct[main[0]]&correct[main[1]]
    either=correct[main[0]]|correct[main[1]]
    anywhere=set.union(*correct.values())
    repeat=set.union(*(set.intersection(*(correct[tag] for tag in x["tags"]))for x in agg["families"].values()))
    by={}
    native=c.Counter(); action=c.Counter(); actual=[]
    for k in sorted(set(kinds.values())):
        ids={i for i,v in kinds.items() if v==k}
        hard=ids-either
        counts=c.Counter()
        for t in main:
            for u in ids:
                q=view[t][u]
                for e in q["events"]:
                    if e["event"]=="native_decision":
                        label=e["decision"]
                        native[label]+=1
                        if label in ("selected","only_valid"):
                            actual.append(dict(run=t,id=u,kind=k,fast=q["fast"],final=q["final"],versus_ezoom=view[t.replace("ymbpick","ezoom")][u]["final"]))
                    if e["event"]=="native_action":action[e["region"]]+=1
                if u in hard:counts[q["last"]]+=1
        by[k]=dict(count=len(ids),correct_both=len(ids&last),seed_sensitive=len(ids&(either-last)),wrong_both=len(hard),
                   wrong_both_seen_right=len(hard&anywhere),wrong_both_repeated_right_elsewhere=len(hard&repeat),
                   never_correct=len(ids-anywhere),wrong_both_routes=counts,raw_points=points(k))
    pairs={}
    for name,other in (("mb",base),("ezoom",["z7ezoom_a","z7ezoom_b"])):
        for t,r in zip(main,other):
            pairs[t+"_vs_"+name]=dict(wins=c.Counter(kinds[u]for u in correct[t]-correct[r]),
                                     losses=c.Counter(kinds[u]for u in correct[r]-correct[t]),delta=(scores[t]-scores[r])/28)
    result=dict(scope="Post hoc error triage only. Never feed this report into inference or training. Repeated successes elsewhere are diagnostic, not an oracle policy.",
          totals=totals,rounds=len(sets),stable_mb=len(stable),stable_release=len(last),
          recovered_math=[dict(id=u,hits=[good(view[t][u]) for t in main],methods=[view[t][u]["last"] for t in main]) for u in sorted(guard)],
          by_kind=by,decisions=native,regions=action,overrides=actual,comparisons=pairs)
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))
    target=Z/"audit_noon.json"
    if target.exists(): assert load(target.name)==result
    else:
        with target.open("x",encoding="utf8")as f:json.dump(result,f,indent=2,sort_keys=True,ensure_ascii=False)
if __name__=="__main__":
    assert __debug__
    audit()
