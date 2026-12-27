"""Synthetic scoring fixtures against the unmodified local judge. Use -B."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[4]/'final-project-arena'))
from practice import pk
import arena_sim as sim
assert [pk.POINTS.get(s,10) for s in pk.PLAN]==sim.V

def game(i,skew=.25):
    cards=[pk.Card(kind=s,prompt='?',hint='hint') for s in pk.PLAN]
    g=pk.Game(pk.Setup(cards=cards))
    g.online=dict(A=True,B=True)
    g.number=i
    g.open_card()
    g.receipts=dict(A=0,B=skew)
    g.deadline=0
    g.tick()
    return g

assert game(0,.251).phase=='sync_error'
g=game(0)
assert g.phase=='buzz'
g.deadline=0
g.tick()
assert g.score==dict(A=-5,B=-5)
g=game(8)
g.play('A','buzz')
g.used['A']=2
d=g.deadline
g.play('A','help')
assert g.deadline==d+10 and g.score['A']==-5
g.play('A','answer','A')
g.judge('wrong')
assert g.inherited=='B'
g.play('B','answer','B')
g.judge('correct')
assert g.score==dict(A=-10,B=10)
g=game(10)
g.play('B','buzz')
g.play('B','answer','x')
g.judge('wrong')
g.play('A','answer','x')
g.judge('wrong')
assert g.score==dict(A=-5,B=-5)
for solved in (False,True):
    g=game(14)
    g.play('A','buzz')
    for t in range(1,21):
        assert g.score==dict(A=0,B=0)
        g.play(g.active,'ask' if t%2 else 'answer','x')
        g.judge('correct' if solved and t==20 else 'inappropriate' if t%2 else 'wrong')
    assert g.score==(dict(A=0,B=25) if solved else dict(A=-5,B=-5))
print('pk fixtures passed')
