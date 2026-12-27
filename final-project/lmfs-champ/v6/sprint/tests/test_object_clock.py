"""Public-state tests across the judge time budget and shared-turn clock."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from harness.object_policy import ObjectPolicy

class Clock(IsolatedAsyncioTestCase):
    async def run_policy(self,turn,secs,early,opponent=(),own=()):
        events=[]
        for n in range(1,turn):
            side='A' if n%2==1 else 'B'
            guess=(n in own if side=='A' else n in opponent)
            events.extend([dict(action='answer' if guess else 'ask',number=16,turn=n,team=side,value=str(n)),
                           dict(action='wrong' if guess else 'no',number=16,turn=n,team=side)])
        async def gen(*a):return '合成'
        with patch.dict('os.environ',V7_OBJECT_EARLY=str(int(early))):
            decision=await ObjectPolicy(mode='adaptive_ef').decide(dict(
               active='A',turn=turn,phase='answer',remaining=secs,rev=250,events=events),gen)
        self.assertEqual(decision.diagnostics['remaining'],21-turn)
        return decision.action

    async def test_last_turn_and_short_clock(self):
        for early in (True,False):
            self.assertEqual(await self.run_policy(1,.3,early),'ask')
            self.assertEqual(await self.run_policy(19,9.9,early),'answer')
            self.assertEqual(await self.run_policy(20,9.9,early),'answer')
    async def test_conditional_first_guess(self):
        self.assertEqual(await self.run_policy(5,9,False,[2,4]),'ask')
        self.assertEqual(await self.run_policy(5,9,True,[2,4]),'answer')
        self.assertEqual(await self.run_policy(5,9,True,[4]),'ask')
        self.assertEqual(await self.run_policy(7,9,True,[4,6],[5]),'ask')
        self.assertEqual(await self.run_policy(7,9,True,[2,6]),'ask')
