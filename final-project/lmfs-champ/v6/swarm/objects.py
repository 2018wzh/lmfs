"""Audit the 192 played games. Use counts and action order only. Never replay private targets."""
from pathlib import Path
from collections import Counter
import json,statistics
root=Path(__file__).resolve().parent
rows=list(map(json.loads,(root.parent/'evidence/obj_title_complete/games.jsonl').read_text('utf8').splitlines()))
assert len(rows)==len({r['game_id'] for r in rows})==192 and all(r['valid'] for r in rows)
def opportunity(r):
    past=[]
    for t in r['transcript']:
        if t['actor']=='opponent':past.append(t['action'])
        elif past[-2:]==['answer','answer']:return True
    return False
def group(g):
    losses=[r for r in g if r['outcome']=='loss']
    missing=[r for r in losses if not r['student_guess_count']]
    first=[r['first_guess_turn'] for r in g if r['first_guess_turn']]
    return dict(n=len(g),outcomes=Counter(r['outcome'] for r in g),mean_net=round(statistics.mean(r['net_score'] for r in g),5),
        student_asks=sum(r['student_ask_count'] for r in g),student_guesses=sum(r['student_guess_count'] for r in g),
        guessers=len(first),first_guess_turn_median=statistics.median(first),lost_before_own_guess=len(missing),
        zero_guess_loss_rounds=Counter(r['turns'] for r in missing),could_react_after_two_opponent_guesses=sum(map(opportunity,missing)),
        opp_wins_immediately_after_ask=sum(bool(r['opp_win_immediately_after_our_ask']) for r in g),
        degraded_games=sum(bool(r['degraded_turns']) for r in g))
result={k:group([r for r in rows if r['opponent']==k]) for k in ('guesser','asker')}
result['both']=group(rows)
(root/'objects.json').write_text(json.dumps(result,indent=2)+'\n','utf8')
print(result['guesser'])
