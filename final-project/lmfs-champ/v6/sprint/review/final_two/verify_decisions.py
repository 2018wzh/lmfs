"""Static replay of redacted grades and event counts. No model or raw task data."""
import json
from pathlib import Path
from collections import Counter
from statistics import stdev

HERE = Path(__file__).resolve().parent
read = lambda name: json.loads((HERE.parent/name).read_text("utf8"))
dev, play = read("dev.json"), read("practice.json")
tags = ("mb_tuning2","mb_tuning","shared_retest","mb_shared_4")
assert [dev["evidence"][t]["seed"] for t in tags] == [6101,6102,6101,6102]
qs = {k:v for k,v in dev["questions"].items() if v["kind"]!="object"}
assert len(qs)==392
def hit(d):
    return d["final"]=="correct"
def weight(q):
    return 15 if q["kind"] in ("code","cast") else 10
def risk(d):
    return d.get("verify_decision") in ("high_disagreement_keep_fast","split_1_1_top","fast_fallback_no_calc")

sets=[]
scores=[]
for tag in tags:
    rows={k:q["runs"][tag] for k,q in qs.items()}
    math={k:r for k,r in rows.items() if qs[k]["kind"]=="math"}
    a={k for k,x in math.items() if risk(x)}
    sets.append(a)
    assert all(math[k]["conflict"] for k in a)
    rest=[v for k,v in math.items() if k not in a and v["conflict"]]
    strong=[v for v in rest if v["verify_decision"] in ("fast_plus_multi_calc_agree","multi_calc_consensus")]
    cpu={k for k,x in rows.items() if x["source"]=="arc_cpu_solver"}
    late=[x for k,x in rows.items() if qs[k]["kind"]=="arc" and x["ms"]>=4700]
    scores.append(sum(weight(qs[k])*hit(x) for k,x in rows.items())/28)
    assert abs(scores[-1]-dev["evidence"][tag]["score"])<1e-6
    print(tag,"mean",round(scores[-1],4),"seven_calls",sum(x["n"] for x in rows.values()))
    print("math risk: count, correct, any cut, max ms",len(a),sum(hit(rows[k]) for k in a),
          sum(bool(rows[k]["cut"]) for k in a),max(rows[k]["ms"] for k in a))
    print("other conflict, strong: count/correct",len(rest),sum(map(hit,rest)),len(strong),sum(map(hit,strong)))
    print("math rescues/losses",sum(hit(x) and x["fast"]=="wrong" for x in math.values()),
          sum(not hit(x) and x["fast"]=="correct" for x in math.values()))
    print("arc cpu/late totals and hits",len(cpu),sum(hit(rows[k]) for k in cpu),len(late),sum(map(hit,late)))
    if tag in tags[:2]:
        cards=play["sprint_best"]["cards"]
        print("matched practice ARC CPU, math risk",len(cpu & cards.keys()),len(a & cards.keys()))
        print("math risk with help, wrong",[(cards[k]["counts"].get("help",0),cards[k]["counts"].get("wrong",0)) for k in a & cards.keys()])
a,b,*_=sets
print("intersection/union (extra, all)",len(a&b),len(a|b),len(set.intersection(*sets)),len(set.union(*sets)))
print("all four wrong in union",sum(all(not hit(qs[k]["runs"][r]) for r in tags) for k in set.union(*sets)))
print("best seed score sample SD",stdev(scores[:2]))
print("best outcome pairs",Counter(tuple(hit(v["runs"][t]) for t in tags[:2]) for v in qs.values()))
print("changed outputs",sum(q["runs"][tags[0]]["eq_final"]!=q["runs"][tags[1]]["eq_final"] for q in qs.values()))
for x,y in zip(tags[:2],tags[2:]):
    diff=Counter()
    net=Counter()
    for q in qs.values():
        m,n=q["runs"][x],q["runs"][y]
        diff[q["kind"]]+=m["n"]-n["n"]
        net[q["kind"]]+=weight(q)*(hit(m)-hit(n))
    print(x,"extra calls",dict(diff),"weighted delta",dict(net))
for tag,trace in play.items():
    counts={}
    usage=Counter()
    turns=Counter()
    for key,q in trace["cards"].items():
        counts.setdefault(q["kind"],Counter()).update(q["counts"])
        for side,a in q["agents"].items():
            usage[(key.rsplit("-",1)[0],side)]+=a["help"]
            if q["kind"]=="object":
                turns.update(x["turn"] for x in a["actions"] if x["action"]=="answer")
    print(tag,"help totals by seat",sorted(usage.values()),"object guesses",dict(turns))
    for kind,c in counts.items():
        print(kind, {k:c[k] for k in ("answer","ask","no","correct","wrong","help")})
print("P305T only",read("../object_summary.json")["mean_paired_net"])
