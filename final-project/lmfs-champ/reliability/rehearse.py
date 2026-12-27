"""Dev-only local protocol exercise. Verdicts are proxies, never official grades."""
import asyncio
import hashlib
from collections import Counter
import json
from pathlib import Path
import re
import sys
import httpx

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from practice import pk


def norm(s):
    return re.sub(r'[\s，。！、？!?.,]+', '', s.casefold())


def aliases(ref):
    names = ref.split('。')[0].split('裁判口径')[0]
    return {norm(s) for s in re.split(r'其他可接受写法[：:]|[/、,，;；\n]', names) if norm(s)}


def grade(kind, text, ref, hint=False, checks=None):
    if not text.strip():
        return False
    if kind == 'code':
        cases = (checks or {}).get('cases', [])
        return bool(cases and checks.get('status') == 'done' and all(c['passed'] for c in cases))
    if kind == 'arc':
        try:
            return json.dumps(json.loads(text)) == json.dumps(json.loads(ref))
        except ValueError:
            return False
    if kind == 'math':
        m = re.search(('求助单选' if hint else '直接作答') + r'[：:]\s*([^\n]+)', ref)
        if hint:
            return bool(m and text.strip().upper() == m[1].strip().upper())
        target = m[1].strip() if m else ref.strip()
        try:
            import math
            return math.isclose(float(text), float(target), rel_tol=1e-6, abs_tol=1e-6)
        except ValueError:
            return text.strip() == target
    if kind == 'poem':
        missing, _, full = ref.split('待填部分')[-1].partition('完整原文')
        return bool(norm(text)) and norm(text) in (norm(missing), norm(full))
    return norm(text) in aliases(ref)


class ObservedGame(pk.Game):
    illegal = 0

    def play(self, *args):
        try:
            super().play(*args)
        except ValueError:
            self.illegal += 1
            raise


def summarize(events, kinds):
    rows = []
    for number, kind in enumerate(kinds, 1):
        ev = [e for e in events if e['number'] == number]
        counts = Counter(e['action'] for e in ev)
        assert counts['buzz'] + counts['no_buzz'] == 1
        rows.append(dict(number=number, kind=kind, counts=dict(counts),
                         helps=[e['team'] for e in ev if e['action']=='help'],
                         tiles=[e['tiles'] for e in ev if e.get('tiles') and e['action'] in
                                ('start','next','pick','help')],
                         elapsed_s=round(ev[-1]['at']-ev[0]['at'], 3)))
    return rows


async def health(client, busy):
    for port in (18101,18102):
        r = await client.get(f'http://127.0.0.1:{port}/health')
        expected = (409,'busy','1') if busy else (200,'ready','1')
        assert (r.status_code,r.text,r.headers.get('x-lmfs-agent')) == expected


def load_bank(bank):
    manifest = json.loads((HERE/'contracts/split_manifest.json').read_text())
    splits = manifest['splits']
    if bank not in set(splits['dev']) - set(splits['calib']) - set(splits['locked_holdout']):
        raise ValueError('Dev only')
    data = (ROOT/'benchmark/banks'/bank/'cards.json').read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != manifest['remote_bank_sha256'][bank]:
        raise ValueError(f'Dev bank {bank} changed')
    return json.loads(data), digest


async def match(bank, out, client):
    raw, digest = load_bank(bank)
    cards = [pk.Card(**c) for c in raw]
    pk.prepare(cards)
    g = ObservedGame(pk.Setup(cards=cards,preview_seconds=5,answer_seconds=10,
        code_seconds=30,help_seconds=10,receipt_skew_ms=1000,buzz_seconds=20))
    g.bank = bank
    g.ports = dict(A='127.0.0.1:18101', B='127.0.0.1:18102')
    await health(client, False)
    task = asyncio.create_task(pk.supervise(g))
    try:
        async with asyncio.timeout(10):
            while len(g.online) < 2:
                await asyncio.sleep(.02)
        await health(client, True)
        g.judge('start')
        last = 0
        while not task.done():
            if last != g.number:
                print(bank, g.number, g.card.kind, g.used, flush=True)
                last = g.number
            if g.phase in ('sync_error','aborted') or (g.phase != 'finished' and len(g.online) != 2):
                raise RuntimeError((g.phase, g.number, list(g.online)))
            # Official dispatch handles result -> next and timeout -> wrong.
            if g.phase == 'judge' and g.pending['type'] != 'timeout':
                kind, text, ref = g.card.kind, g.pending['text'], g.card.reference
                if g.pending['type'] == 'ask':
                    # Only literal alias mentions are supported by this mock.
                    g.judge('yes' if any(a in norm(text) for a in aliases(ref)) else 'no')
                else:
                    if kind == 'code':
                        async with asyncio.timeout(15):
                            while g.checks[g.check_rev]['status'] == 'running':
                                await asyncio.sleep(.01)
                    ok = grade(kind,text,ref,bool(g.hints.get(g.active)),g.checks.get(g.check_rev))
                    g.judge('correct' if ok else 'wrong')
            await asyncio.sleep(.02)
        await task
        assert g.phase == 'finished'
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        (out/f'{bank}.json').write_text(json.dumps(dict(events=g.events,checks=g.checks),
                                                    ensure_ascii=False,indent=2))
    await asyncio.sleep(.4)
    await health(client,False)
    rows = summarize(g.events,pk.PLAN)
    assert Counter(t for row in rows for t in row['helps']) == Counter(g.used)
    counts = Counter(e['action'] for e in g.events)
    return dict(bank=bank, sha256=digest, cards=rows, counts=dict(counts), used=g.used, health_ok=True,
                illegal=g.illegal, paid=sum(max(0,n-2) for n in g.used.values()),
                proxy_score=g.score)


async def main(out):
    banks = ['01','03','06']
    matches = []
    async with httpx.AsyncClient(trust_env=False) as client:
        for bank in banks:
            m = await asyncio.wait_for(match(bank,out,client),timeout=700)
            matches.append(m)
            print(bank, m['counts'], flush=True)
            (out/'report.json').write_text(json.dumps(matches,indent=2))


if __name__ == '__main__':
    asyncio.run(main(Path(sys.argv[1])))
