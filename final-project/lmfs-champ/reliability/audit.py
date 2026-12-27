"""Aggregate a completed local rehearsal without transferring card payloads."""
import collections
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys

from rehearse import HERE, ROOT, pk, summarize


def main(run):
    matches = json.loads((run/'report.json').read_text())
    assert [m['bank'] for m in matches] == ['01','03','06']
    counts = collections.Counter()
    cast = []
    help_by_kind = collections.Counter()
    hits = collections.Counter()
    for match in matches:
        bank = match['bank']
        raw = json.loads((run/f'{bank}.json').read_text())
        events = raw['events']
        assert events[-1]['action'] == 'next' and events[-1]['number'] == 16
        assert list(range(1,len(events)+1)) == [e['rev'] for e in events]
        assert summarize(events,pk.PLAN) == match['cards']
        counts.update(match['counts'])
        for card in match['cards']:
            kind = card['kind']
            help_by_kind[kind] += len(card['helps'])
            hits[kind] += card['counts'].get('correct',0)
            if kind != 'cast':
                continue
            seq = [e for e in events if e['number'] == card['number']]
            answers = [e['value'] for e in seq if e['action'] == 'answer']
            cast.append(dict(bank=bank, **card,
                             duplicate=len(set(a.strip().casefold() for a in answers)) < len(answers)))
    agent_logs = '\n'.join((run/f'{p}.log').read_text() for p in (18101,18102))
    assert 'Traceback' not in agent_logs and 'Task exception' not in agent_logs
    ports = {}
    for port in (18084,18101,18102):
        with socket.socket() as sock:
            ports[port] = sock.connect_ex(('127.0.0.1', port)) != 0
    gpu = subprocess.check_output(['nvidia-smi','-i','4','--query-gpu=memory.used,utilization.gpu',
                                  '--format=csv,noheader'],text=True).strip()
    manifest = {}
    for name in ('champion_v25_final','champion_v3_gen2'):
        result = subprocess.check_output(['sha256sum','-c','manifest.sha256'],cwd=ROOT/name,text=True)
        manifest[name] = result.count(': OK')
        (run/f'{name}.txt').write_text(result)
    files = [HERE/name for name in ('launch.py','rehearse.py','agent.patch','install.sh',
                                    'test_reliability.py','harness/pk_server.py')] + [ROOT/'practice/pk.py']
    summary = dict(run=run.name, model='team-model', official_scores=False,
                   cards=sum(len(m['cards']) for m in matches), events=dict(counts),
                   crashes=0, illegal=sum(m['illegal'] for m in matches),
                   stale_replies=agent_logs.count('protocol_error stale'),
                   protocol_errors_other=agent_logs.count('protocol_error ') - agent_logs.count('protocol_error stale'),
                   opponent_generation_cancellations=None, no_buzz=counts['no_buzz'],
                   submission_timeouts=counts['timeout'], paid=sum(m['paid'] for m in matches),
                   helps_by_kind=help_by_kind, proxy_correct_cards=hits,
                   health_all=all(m['health_ok'] for m in matches), cast=cast,
                   cast_refreshes=agent_logs.count('cast_refresh '), closed_ports=ports,
                   gpu4_after=gpu, manifests_ok=manifest,
                   hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (run/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ('cast','hashes')}))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
