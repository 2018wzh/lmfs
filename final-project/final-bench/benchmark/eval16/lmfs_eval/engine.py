"""Diagnostic trials, each starting with fresh scores, history and help allowance."""
import asyncio
import copy
import hashlib
import importlib
import json
import random
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from examples.model_client import ModelClient
from examples.pk_agent import decide
from practice import pk
from .client import RequestFailure
from .grading import grade, code_grade

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'benchmark'))
import run_bank
KINDS=tuple(dict.fromkeys(pk.PLAN))
TILE_PRIORITY=(5,1,9,3,7,2,4,6,8)


class Direct:
    """Stable direct baseline independent of future edits to student_agent.py."""
    def __init__(self,model,**kwargs):
        self.model=model
    async def reset(self):pass
    async def on_preview(self,state):pass
    async def should_buzz(self,state):return True
    async def should_help(self,state):return False
    async def choose_tile(self,state):
        return next(i for i in TILE_PRIORITY if i not in state['tiles'])
    async def answer(self,state):
        return await self.model.infer(state)
    async def ask_or_guess(self,state):
        text=(await self.model.infer(state)).strip()
        m=re.match(r"^(ask|提问|answer|guess|猜测|答案)(?:\s*[:：]\s*|\s+)(.+)$",text,re.I|re.S)
        if m:
            return ("ask" if m[1].lower() in ("ask","提问") else "answer",m[2].strip())
        return ("ask" if text.endswith(("?","？")) else "answer",text)


def agent_class(spec):
    if spec=='direct':
        return Direct
    mod,sep,name=spec.partition(':')
    if not sep or not name.isidentifier() or not all(n.isidentifier() for n in mod.split('.')):
        raise ValueError("自研入口用 examples.student_agent:StudentAgent 或其他 模块:类")
    return getattr(importlib.import_module(mod),name)


def load_bank(name):
    if name=='official':
        rows=json.loads((ROOT/'dev_questions/cards.json').read_text('utf8'))
    else:
        if name not in run_bank.banks():raise ValueError('未知题库 '+name)
        patch=run_bank.BANKS/name/'patch.json'
        base=''
        if patch.is_file():
            if patch.is_symlink():raise ValueError('不支持符号链接补题')
            base=json.loads(patch.read_text('utf-8-sig')).get('base','')
        rows=run_bank.load(name)
    cards=[pk.Card(**v) for v in rows]
    pk.prepare(cards,run_bank.ORDER,verify_only=True)
    return cards


def plan(args):
    for bank in args.banks:
        cards=load_bank(bank)
        idx=list(range(16))
        if args.draw=='match':
            # Follow the attached runtime.draw order and sampling exactly, retaining slot IDs.
            rng=random.Random(args.seed)
            for start,stop in ((0,2),(2,4),(6,8),(8,10),(10,12),(12,14),(14,16)):
                idx[start:stop]=rng.sample(idx[start:stop],stop-start)

        for pos,slot in enumerate(idx,1):
            c=cards[slot]
            if args.draw=='all':
                pos=slot+1
            if c.kind not in args.kinds:continue
            if args.hints in ('paired','always') and c.kind not in ('math','poem','picture','cast'):continue
            scenarios=['none','always'] if args.hints=='paired' and c.kind in ('math','poem','picture','cast') else [args.hints if args.hints!='paired' else 'none']
            if c.kind=='cast' and args.cast_sweep:
                scenarios=['tile1','tile2','tile3','full']
            if args.mode=='policy':
                scenarios=['policy']
            for scenario in scenarios:
                yield bank,slot+1,pos,scenario,c


def game_for(card,position,seed,key):
    # No future cards or prior answers in player state. One isolated first-answer trial.
    if not 1<=position<=len(pk.PLAN) or pk.PLAN[position-1]!=card.kind:
        raise ValueError("题库槽位与比赛题号不匹配")
    c=card.model_copy(deep=True)
    pk.prepare([c],[c.kind])
    setup=SimpleNamespace(cards=[c]*position,**pk.Timing().model_dump())
    g=pk.Game(setup)
    g.online={'A':True,'B':True}
    g.number=position-1
    g.judge('start')
    if c.kind=='cast':
        rng=random.Random(f'{seed}:{key}')
        g.help_order=rng.sample(range(1,10),9)
        g.tiles=[]
        g.tile(g.help_order[0])
        g.events[-1]['tiles']=g.tiles.copy()
    return g


def state(g,remaining,role='A'):
    v=copy.deepcopy(g.view(role))
    for k in ('reference','pending','checks','audit','questions'):
        v.pop(k,None)
    v['remaining']=max(0.,remaining)
    return v


async def bounded(func,seconds):
    start=time.monotonic()
    async with asyncio.timeout(max(.001,seconds)):
        result=await func()
    if time.monotonic()-start>seconds:raise TimeoutError
    return result


def human(prompt,valid=None):
    while True:
        try:s=input(prompt).strip()
        except EOFError:raise ValueError('missing judge input') from None
        if s and (valid is None or s in valid):return s


async def object_trial(g,agent,row,api,args):
    """A vs a human B, with human feedback. The agent never sees the target."""
    print('仅裁判可见 |',g.card.reference)
    row['turns']=[]
    elapsed=0.
    while g.phase=='answer':
        team=g.active
        n=g.turn
        if team=='A':
            api.phase='answer'
            start=time.monotonic()
            limit=float(g.setup.answer_seconds)
            try:
                while True:
                    left=limit-(time.monotonic()-start)
                    if left<=.15:raise TimeoutError
                    call=lambda:decide(agent,state(g,left),False)
                    action,value=await bounded(call,left-.15)
                    if action!='help':break
                    g.deadline=start+limit
                    g.play('A','help')
                    limit+=g.setup.help_seconds
                    g.deadline=None
                    row['helped']=True
                    row['steps'].append(dict(turn=n,action='help',at=time.monotonic()-start))
                if action not in ('ask','answer'):raise ValueError('unexpected action')
            except TimeoutError:
                action,value='timeout',''
            dt=time.monotonic()-start
            elapsed+=dt
            row['seconds']=elapsed
            row['late']=row['late'] or action=='timeout'
            print(n,team,action,value)
        else:
            action=human('B 队动作 ask / answer > ',('ask','answer'))
            value=human('B 队公开内容 > ')
            dt=None
        if action=='timeout':
            g.deadline=0
            g.tick()
            verdict='wrong'
        else:
            g.deadline=None
            g.play(team,action,value)
            verdict=human('裁判按实际语义判 yes/no/inappropriate/correct/wrong > ',
                          ('yes','no','inappropriate','correct','wrong'))
        row['turns'].append(dict(team=team,turn=n,action=action,value=value,verdict=verdict,seconds=dt))
        g.judge(verdict)
    row['outcome']=next((t['team'] for t in row['turns'] if t['verdict']=='correct'),'unresolved')
    row['status']='correct' if row['outcome']=='A' else 'wrong'
    row['reason']='human_object'
    row['object_net']=g.score['A']
    row['answer']=next((t['value'] for t in reversed(row['turns']) if t['team']=='A'),'')
    # Per-turn timeouts already adjudicated. There is no 10-second total object deadline.
    row['turn_timeouts']=sum(t['action']=='timeout' for t in row['turns'])
    row['late']=False


async def trial(args,job,api,cls):
    bank,slot,position,scenario,card=job
    ident=f'{bank}-{slot:02}-{scenario}'
    g=game_for(card,position,args.seed,f'{bank}-{slot}')
    row=dict(id=ident,bank=bank,slot=slot,number=position,kind=card.kind,scenario=scenario,
             fingerprint=hashlib.sha256(card.model_dump_json().encode()).hexdigest(),
             points=pk.POINTS.get(card.kind,10),answer='',status='error',reason='',
             seconds=None,late=False,helped=False,tiles=[],steps=[],preview_s=0.,buzz_s=0.,
             budget_s=30 if card.kind=='code' else 10)
    api.calls=[]
    start=None
    try:
        agent=cls(ModelClient(api,args.model),help_if_free=args.help_if_free)
        api.phase='reset'
        await bounded(agent.reset,5.)
        if args.mode=='policy':
            api.phase='preview'
            s=time.monotonic()
            try:
                await bounded(lambda:decide(agent,state(g,5.),False),4.85)
            except TimeoutError:
                row['preview_cancelled']=True
            row['preview_s']=time.monotonic()-s
        g.receipts={'A':1.,'B':1.}
        g.deadline=0;g.tick()
        if args.mode=='policy':
            api.phase='buzz'
            s=time.monotonic()
            try:
                buzz=await bounded(lambda:decide(agent,state(g,20.),False),19.85)
            finally:row['buzz_s']=time.monotonic()-s
            if not buzz:
                row.update(status='skip',reason='no_buzz')
                return row
        g.play('A','buzz')
        g.deadline=None
        if card.kind=='object':
            await object_trial(g,agent,row,api,args)
            return row

        start=time.monotonic()
        for step in range(5):
            left=row['budget_s']-(time.monotonic()-start)
            api.phase='answer'
            snapshot=state(g,left)
            async def act():
                if args.mode=='policy':
                    return await decide(agent,snapshot,False)
                if scenario in ('tile1','full') and card.kind=='cast':
                    if scenario=='full':
                        for i in range(1,10):
                            if i not in g.tiles:g.tile(i)
                        snapshot.update(image=g.image,tiles=g.tiles.copy())
                    return 'answer',await agent.answer(snapshot)
                if card.kind=='cast' and 'A' not in g.picked:
                    return 'pick',await agent.choose_tile(snapshot)
                if scenario in ('always','tile3') and not row['helped']:
                    return 'help',None
                return 'answer',await agent.answer(snapshot)

            remaining=args.ceiling-(time.monotonic()-start)
            if remaining<=0:raise TimeoutError
            action,value=await bounded(act,remaining)
            elapsed=time.monotonic()-start
            row['seconds']=elapsed
            row['steps'].append({'action':action,'at':elapsed})
            if elapsed>row['budget_s']:row['late']=True
            if action=='answer':
                if not isinstance(value,str):
                    row.update(status='wrong',reason='invalid_type_'+type(value).__name__)
                    return row
                try:value.encode('utf-8')
                except UnicodeEncodeError:
                    row.update(status='wrong',reason='invalid_unicode')
                    return row
                if not value.strip() or len(value)>32000:
                    row.update(status='wrong',reason='invalid_output')
                    return row
                row['answer']=value
                if card.kind=='code':
                    row['status'],row['reason']=await code_grade(value,card.reference,args.docker)
                else:
                    row['status'],row['reason']=grade(card,value,row['helped'])
                return row
            if action not in ('pick','help'):raise ValueError('invalid action')
            if row['late']:
                row.update(status='timeout',reason='late_action')
                return row
            g.deadline=start+row['budget_s']
            g.play('A',action,value)
            g.deadline=None
            if action=='help':
                row['budget_s']+=g.setup.help_seconds
                row['helped']=True
        raise ValueError("action limit")
    except TimeoutError:
        row.update(status='timeout',late=True,reason='hard_timeout')
    except RequestFailure as exc:
        row.update(status='error',reason='api_'+str(exc))
    except ValueError as exc:
        if card.kind=='math' and row['helped'] and '选项字母' in str(exc):
            row.update(status='wrong',reason='letter_format',
                       answer=api.calls[-1].get('output','') if api.calls else '')
        else:
            row.update(status='error',reason='agent_ValueError')
    except Exception as exc:
        row.update(status='error',reason='agent_'+type(exc).__name__)
    finally:
        if row['reason']=='letter_format' and start is not None:
            row['seconds']=time.monotonic()-start
            row['late']=row['seconds']>row['budget_s']
        if row['status'] in ('timeout','error') and start is not None:
            row['seconds']=time.monotonic()-start
        row['tiles']=g.tiles.copy()
        row['calls']=api.calls.copy()
    return row
