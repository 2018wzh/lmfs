"""Synthetic measurements for the deadline replay and the practice clock."""
import unittest
from types import SimpleNamespace
from deadline_curve import curve
from replay_clock import sample
class Timing(unittest.TestCase):
    def test_no_lookahead(self):
        rows=[dict(kind='code',fast_ms=1250,final_ms=5500,fast='x',final='y',fast_grade='wrong',final_grade='correct'),
              dict(kind='math',fast_ms=900,final_ms=5500,fast='x',final='y',fast_grade='correct',final_grade='wrong'),
              dict(kind='arc',fast_ms=300,final_ms=4700,fast='',final='y',fast_grade='wrong',final_grade='correct')]
        z=curve(rows)
        self.assertEqual(z['full_raw'],25)
        self.assertEqual(z['points'][1000]['empty'],2)
        self.assertEqual(z['points'][4700],dict(correct=2,empty=0,raw=20,late=2,gained_later=1,lost_later=1))
        self.assertEqual(z['points'][6000]['raw'],25)

    def test_fresh_deadline_after_help(self):
        states=[dict(rev=1,ms=100.,phase='preview'),dict(rev=2,ms=5100.,phase='buzz'),
                dict(rev=3,ms=5102.,phase='answer',active='A',deadline_ms=15102.),
                dict(rev=4,ms=6150.,phase='answer',active='A',deadline_ms=25102.),
                dict(rev=5,ms=13402.,phase='judge')]
        deliveries=[dict(rev=1,send_ms=101.,received_ms=r) for r in (110.,112.)]
        events=[dict(rev=i+1,action=a,team='A',number=1,ack_skew_ms=2.) for i,a in enumerate(['start','buzz_open','buzz','help','answer'])]
        g=SimpleNamespace(audit=dict(states=states,deliveries=deliveries),events=events,setup=SimpleNamespace(cards=[SimpleNamespace(kind='math')]))
        obs=sample(g)
        self.assertEqual(obs['preview_to_ack'],[10.,12.])
        self.assertEqual(obs['send_to_ack'],[9.,11.])
        self.assertEqual(obs['buzz_open_to_winner'],[2.])
        self.assertEqual(obs['accepted_margin'],[11700.])
        self.assertEqual(obs['math_accepted_margin'],[11700.])
        self.assertEqual(obs['last_view_to_action'],[7252.])
        events[-1]['team']='B'
        with self.assertRaises(AssertionError):sample(g)
class ActionLog(unittest.IsolatedAsyncioTestCase):
    async def test_counts_stale_by_action_without_changing_frames(self):
        from collections import Counter
        from replay_audit import Tap
        class Socket:
            subprotocol='lmfs.v1'
            async def __aiter__(self):
                yield '{"action":"buzz","rev":2}'
                yield '{"action":"answer","rev":4}'
            async def send(self,raw):
                sent.append(raw)
        sent=[]
        stats=dict(attempts=Counter(),stale=Counter())
        tap=Tap(Socket(),stats)
        self.assertEqual(tap.subprotocol,'lmfs.v1')
        async for raw in tap:
            if 'buzz' in raw:await tap.send('{"error": "stale"}')
            else:await tap.send('{"phase":"answer"}')
        self.assertEqual(sent,['{"error": "stale"}','{"phase":"answer"}'])
        self.assertEqual(stats['attempts'],{'buzz':1,'answer':1})
        self.assertEqual(stats['stale'],{'buzz':1})
if __name__=='__main__':unittest.main()
