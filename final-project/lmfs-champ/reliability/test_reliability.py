import asyncio
import hashlib
import json
from pathlib import Path
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

from contracts import prompt_protocol as pp
from harness.pk_server import (MatchSessionHandler, _extract_opponent_wrong_answers,
                               should_request_free_help)
from harness.session import Candidate
from harness.solvers import CastSolver
from serving.backend import VLLMBackend
from launch import wait_ready
from rehearse import HERE, load_bank, grade, summarize, pk


class Tests(unittest.IsolatedAsyncioTestCase):
    def test_alignment(self):
        root = HERE.parent / 'champion_v3_gen2'
        for line in (root/'manifest.sha256').read_text().splitlines():
            digest, rel = line.split()
            if rel.split('/')[0] not in ('contracts','harness','serving'):
                continue
            self.assertEqual(hashlib.sha256((root/rel).read_bytes()).hexdigest(), digest)
            actual = hashlib.sha256((HERE/rel).read_bytes()).hexdigest()
            self.assertEqual(actual != digest, rel == 'harness/pk_server.py')
        self.assertEqual(Path(pk.__file__).resolve(), (HERE.parent/'practice/pk.py').resolve())

    async def test_contract(self):
        backend = VLLMBackend('team-model')
        try:
            for bank in ('01','03','06'):
                cards, _ = load_bank(bank)
                self.assertEqual([c['kind'] for c in cards], pk.PLAN)
                for c in cards:
                    if c['kind'] != 'cast':
                        continue
                    prompt = pp.build_cast_prompt(c['prompt'])
                    self.assertEqual(pp.parse_cast_candidates(prompt), pp.parse_cast_candidates(c['prompt']))
                    self.assertTrue(prompt.endswith(pp.ANSWER_TRIGGER))
                    path, body = backend._body(prompt,c['image'])
                    self.assertEqual(path, '/v1/chat/completions')
                    self.assertEqual(body['model'],'team-model')
            with self.assertRaises(ValueError):
                load_bank('not-dev')
        finally:
            await backend.client.aclose()

    @patch("launch.httpx.Client")
    def test_health_fail_closed(self, client):
        p = Mock()
        p.poll.return_value = None
        with self.assertRaises(TimeoutError):
            wait_ready(p, 'http://127.0.0.1:1', 0)
        p.poll.return_value = 1
        with self.assertRaises(RuntimeError):
            wait_ready(p, 'http://127.0.0.1:1', 1)

    def test_aliases(self):
        self.assertTrue(grade('cast','Abc','甲\n其他可接受写法：ABC'))
        self.assertTrue(grade('object','伞','雨伞 / 伞。按此义项回答'))
        self.assertFalse(grade('object','伞','雨伞。按此义项回答'))
        self.assertFalse(grade('code','def x(): pass',''))
        self.assertTrue(grade('code','pass','',checks=dict(status='done',cases=[dict(passed=True)])))
        self.assertFalse(grade('math','A','',True))
        self.assertTrue(grade('poem','甲乙','待填部分\n乙\n完整原文\n甲乙'))

    def test_events(self):
        events = [dict(number=n,action=a,team='A',at=i) for i,(n,a) in enumerate([
            (1,'buzz'),(1,'help'),(1,'timeout'),(1,'wrong'),(2,'no_buzz')])]
        a,b = summarize(events,['math','cast'])
        self.assertEqual(a['counts']['timeout'],1)
        self.assertEqual(b['helps'],[])
        self.assertEqual(b['counts'],dict(no_buzz=1))

    def test_wrong(self):
        s = dict(kind='cast',team='B',events=[
            dict(action='answer',team='A',turn=1,number=2,value='X'),
            dict(action='wrong',team='A',turn=1,number=2)])
        self.assertEqual(_extract_opponent_wrong_answers(s,1),(['X'],2))
        self.assertEqual(_extract_opponent_wrong_answers(s,2),([],2))
        s['events'][1]['turn'] = 2
        self.assertEqual(_extract_opponent_wrong_answers(s,0),([],2))
        s['events'][0]['correct'] = False
        s['kind'] = 'math'
        self.assertEqual(_extract_opponent_wrong_answers(s,0),(['X'],2))

    async def test_cast(self):
        solver = CastSolver(cast_ensemble=True,cast_temperature=2.394996992501495)
        self.assertFalse(solver.cast_use_pick)
        ws = AsyncMock()
        handler = MatchSessionHandler(None,solvers={'cast':solver},help_if_free=True)
        state = dict(number=1,phase='buzz',team='A',kind='cast',rev=1,remaining=2,
                     tiles=[1],events=[],used={'A':0},picked=[])
        async def act(**kwargs):
            state.update(kwargs)
            handler.latest = state.copy()
            await handler._decide_and_send(ws,state)
            return json.loads(ws.send.call_args.args[0])
        self.assertEqual((await act())['action'],'buzz')
        self.assertEqual((await act(phase='answer',active='A',rev=2))['value'],5)
        solver.fast = AsyncMock(side_effect=[
            Candidate('X',.2,True,'test',time.monotonic()),
            Candidate('Y',.9,True,'test',time.monotonic())])
        self.assertEqual((await act(rev=3,picked=['A'],tiles=[1,5]))['action'],'help')
        events=[dict(team='A',action='help')]
        self.assertEqual((await act(rev=4,events=events,tiles=[1,5,6]))['value'],'Y')
        self.assertEqual(solver.fast.await_count,2)
        self.assertFalse(should_request_free_help(dict(state,events=[],used={'A':2}),None,smart_help=False))
        await handler._close_current_session()
