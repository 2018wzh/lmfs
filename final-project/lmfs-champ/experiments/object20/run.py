"""Paired 48-game smoke runner. Private records never enter player calls."""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
import statistics
import time

if __package__:
    from .game import Game, PublicState
    from .judge import ChatClient, Judge, load_targets
    from .policies import BeliefEngine, Policy, public_prompt, normalized
else:
    from game import Game, PublicState
    from judge import ChatClient, Judge, load_targets
    from policies import BeliefEngine, Policy, public_prompt, normalized

STRATEGIES = ("Guess-only", "Entropy-first", "Free-Ride")
OPPONENTS = ("asker", "guesser")
SEED = 20261221


def selection(targets, seed):
    rng = random.Random(seed)
    by_category = {}
    for index, row in enumerate(targets):
        by_category.setdefault(row["category"], []).append(index)
    categories = rng.sample(sorted(by_category), 4)
    return [rng.choice(by_category[category]) for category in categories]


def expected_scores(history):
    if history and history[-1].verdict == "correct":
        return (25,0) if history[-1].team == "A" else (0,25)
    return (-5,-5) if len(history)==20 else (0,0)


async def play_game(job, target, judge, engine):
    game = Game(job["first"])
    players = {"A":Policy(job["strategy"],engine),"B":Policy(job["opponent"],engine)}
    record = dict(job, turns=[], valid=False, scoring_errors=0, leakage_errors=0)
    start = time.monotonic()
    try:
        while not game.state.finished:
            state = game.state
            # The entire player interface is a frozen, adjudicated public snapshot.
            assert type(state) is PublicState
            player = players[state.active]
            prompt = json.loads(public_prompt(state))
            if set(prompt)!={"remaining","history"} or any(set(event)!={"actor","action","text","verdict"} for event in prompt["history"]) or len(prompt["history"])!=len(state.history):
                record["leakage_errors"] += 1
                raise ValueError("Player prompt violates public schema")
            turn_start=time.monotonic()
            action = await player.act(state)
            delay=time.monotonic()-turn_start
            wrong = {normalized(event.action.text) for event in state.history if event.action.kind=="answer" and event.verdict=="wrong"}
            if action.kind=="answer" and normalized(action.text) in wrong:
                raise ValueError("Repeated wrong guess")
            judge_start=time.monotonic()
            verdict = await judge.evaluate(target,action)
            judge_latency=time.monotonic()-judge_start
            if verdict.invalid_reason:
                raise ValueError(verdict.invalid_reason)
            after=game.step(action,verdict)
            if after.scores!=expected_scores(after.history) or len(after.history)!=len(state.history)+1 or (not after.finished and (after.active==state.active or after.turn!=state.turn+1)):
                record["scoring_errors"] += 1
                raise ValueError("State or scoring assertion failed")
            belief=player.last_belief
            record["turns"].append({"public":asdict(after.history[-1]),"submitted_as":action.kind,
                "scores":after.scores,"belief":{"p_top1":belief.p_top1,"n_eff":belief.n_eff,
                "information_gain_bits":belief.information_gain,"opponent_last_information_gain_bits":belief.opponent_last_information_gain},
                "player_seconds":delay,"judge_seconds":judge_latency})
        record.update(valid=True,scores=game.state.scores,unresolved=game.state.unresolved,
                      net_score=game.state.scores[0]-game.state.scores[1])
    except Exception as exc:
        record["invalid_reason"]=str(exc)
    record["elapsed_seconds"]=time.monotonic()-start
    return record


def summarize(records, client, judge, engine, targets, chosen, elapsed):
    valid=[g for g in records if g["valid"]]
    groups={}
    for name in STRATEGIES:
        games=[g for g in valid if g["strategy"]==name]
        groups[name]={"valid_games":len(games),"mean_net_score":statistics.mean(g["net_score"] for g in games) if games else None,
                      "win_rate":sum(g["net_score"]>0 for g in games)/len(games) if games else None,
                      "unresolved_rate":sum(g["unresolved"] for g in games)/len(games) if games else None,
                      "mean_game_seconds":statistics.mean(g["elapsed_seconds"] for g in games) if games else None,
                      "mean_player_seconds":statistics.mean(t["player_seconds"] for g in games for t in g["turns"]) if games else None}
    return {"seed":SEED,"scheduled_games":48,"completed_games":len(records),"valid_games":len(valid),
            "invalid_games":len(records)-len(valid),"scoring_assertion_errors":sum(g["scoring_errors"] for g in records),
            "leakage_assertion_errors":sum(g["leakage_errors"] for g in records),
            "max_concurrency":client.max_active,"api_stats":dict(client.stats),"judge_stats":dict(judge.stats),
            "cache_hits":engine.cache_hits,"mean_http_seconds":{k:statistics.mean(v) if v else None for k,v in client.latencies.items()},
            "selected_targets":[{"pair_id":i,"category":targets[index]["category"]} for i,index in enumerate(chosen)],
            "strategies":groups,"elapsed_seconds":elapsed,"invalid_reasons":dict(Counter(g["invalid_reason"] for g in records if not g["valid"])),
            "sample_replays":[{"game_id":g["game_id"],"strategy":g["strategy"],"opponent":g["opponent"],"first":g["first"],
                               "scores":g["scores"],"turns":g["turns"][:3]} for g in valid[:3]]}


async def main(args):
    targets=load_targets(args.facts)
    chosen=selection(targets,SEED)
    client=ChatClient(args.endpoint)
    judge=Judge(client)
    engine=BeliefEngine(client.complete)
    jobs=[{"game_id":f"{pair}-{strategy}-{opponent}-{first}","pair_id":pair,"strategy":strategy,
           "opponent":opponent,"first":first}
          for pair in range(4) for strategy in STRATEGIES for opponent in OPPONENTS for first in ("A","B")]
    # Preserve pairing while interleaving categories; all outbound requests share one semaphore.
    random.Random(SEED).shuffle(jobs)
    started=time.monotonic()
    records=[]
    game_slots=asyncio.Semaphore(2)
    async def scheduled(job):
        async with game_slots:
            return await play_game(job,targets[chosen[job["pair_id"]]],judge,engine)
    tasks=[asyncio.create_task(scheduled(job)) for job in jobs]
    with args.games.open("x",encoding="utf8") as stream:
        for task in asyncio.as_completed(tasks):
            result=await task
            records.append(result)
            stream.write(json.dumps(result,ensure_ascii=False)+"\n")
            stream.flush()
            report=summarize(records,client,judge,engine,targets,chosen,time.monotonic()-started)
            temp=args.report.with_suffix(".tmp")
            temp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
            temp.replace(args.report)
            print(f'{len(records)}/48 valid={report["valid_games"]} max_concurrency={client.max_active} id={result["game_id"]}',flush=True)
    if len(records)!=48 or any(not g["valid"] for g in records):
        raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--facts",type=Path,default=Path(__file__).with_name("object_facts_train.json"))
    parser.add_argument("--endpoint",default="http://127.0.0.1:18080/v1")
    parser.add_argument("--games",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    asyncio.run(main(parser.parse_args()))
