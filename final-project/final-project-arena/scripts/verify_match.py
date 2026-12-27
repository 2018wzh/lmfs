"""Offline consistency checks for a judge export. No model or private bank needed."""
import hashlib
import json
import sys
from pathlib import Path


def verify(log):
    audit = log["audit"]
    issues = []
    def check(ok, message):
        if not ok:
            issues.append(message)

    if log["phase"] in ("finished","aborted"):
        check(audit["dispatch_complete"], "incomplete dispatch")
    settings = log["timing"]
    images = audit["images"]
    for key,image in images.items():
        check(hashlib.sha256(image.encode()).hexdigest()==key, "image hash mismatch")
    deliveries = {}
    for r in audit["deliveries"]:
        rev,team = r["rev"],r["team"]
        pair = deliveries.setdefault(rev,{})
        check(team not in pair, f"{rev} duplicate {team}")
        pair[team]=r
        c=r["context"]
        check(c["rev"]==rev and c["reference"] is None and c["pending"] is None,
              f"{rev} invalid public context")
        check(r["image_id"] is None or r["image_id"] in images,f"{rev} missing image")
        check(r["status"]=="sent" or (r["status"]=="superseded" and c["phase"]=="lobby" and "send_ms" not in r),f"{rev} {team} {r['status']}")
        if r["status"]=="sent":
            check(r["sent_ms"]>=r["send_ms"],f"{rev} send time")
        if "received_ms" in r:
            check(r["received_ms"]>=r["send_ms"],f"{rev} receipt time")
        if len(pair)==2:
            check(all(pair["A"][k]==pair["B"][k] for k in ("context","image_id")),
                  f"{rev} unequal public context")
    score = dict(A=0,B=0)
    used = dict(A=0,B=0)
    preview = None
    check(len(log["events"])==len(audit["states"]), "event count")
    for rev,(e,s) in enumerate(zip(log["events"],audit["states"]),1):
        check(rev==s["rev"]==e["rev"], f"{rev} sequence")
        n,a,t=e["number"],e["action"],e.get("team")
        kind=log["questions"][n-1]["kind"] if n else ""
        prior=score.copy()
        if s["phase"]=="preview":
            preview=rev
        if a=="buzz_open":
            pair=deliveries.get(preview,{})
            times=[r["received_ms"] for r in pair.values() if "received_ms" in r]
            check(len(times)==2,f"{rev} missing preview receipts")
            if len(times)==2:
                skew=abs(times[0]-times[1])
                check(abs(skew-e["ack_skew_ms"])<.006 and skew<=settings["receipt_skew_ms"]+.006,
                      f"{rev} receipt skew")
        if s["phase"]=="answer" and a in ("buzz","wrong","yes","no","inappropriate"):
            base=settings["code_seconds" if kind=="code" else "answer_seconds"]
            check(s["initial_seconds"]==base and abs(s["deadline_ms"]-s["ms"]-1000*base)<100,
                  f"{rev} initial timer")
        if a=="help":
            used[t]+=1
            if used[t]>2:
                score[t]-=5
            h=s["help_timing"]
            check(h and h["added"]==settings["help_seconds"] and
                  abs(h["after"]-h["before"]-h["added"])<.001 and
                  abs(s["deadline_ms"]-h["at_ms"]-1000*h["after"])<1,
                  f"{rev} help time")
        elif a=="correct":
            score[t]+={"cast":15,"code":15,"object":25}.get(kind,10)
        elif a=="no_buzz" or (kind=="object" and e.get("submitted_as") and e["turn"]==20):
            for side in score:
                score[side]-=5
        elif a=="wrong" and kind!="object":
            score[t]-=5
        check(score==e["score"] and s["delta"]=={k:score[k]-prior[k] for k in score},
              f"{rev} score")
    check(log["score"]==score and log["used"]==used, "final totals")
    return issues


if __name__=="__main__":
    record=json.loads(Path(sys.argv[1]).read_text("utf-8-sig"))
    if "audit" not in record:
        sys.exit("旧记录没有新版审计字段，无法复核下发情况")
    findings=verify(record)
    print(*findings,sep="\n")
    print(f"{len(record['events'])} events, {len(findings)} findings")
    sys.exit(bool(findings))
