"""Counts and per-request streaming rates, excluding scorer calls and never exporting text."""
from pathlib import Path
import math,json,sys,re,statistics
ROOT=Path('/sata/public/zhw/lmfs-v6')
def pct(seq,p):
    if not seq:return None
    return round(sorted(seq)[math.ceil(len(seq)*p)-1],2)
def aggregate(rows):
    reqs=[q for r in rows for q in r['requests']]
    stream=[q for q in reqs if isinstance(q.get('token_ids'),list) and q.get('request_id')]
    assert len(stream)==len(set(q['request_id'] for q in stream))
    ttfts=[q['ttft_ms'] for q in stream if q.get('ttft_ms') is not None]
    lengths=[len(q['token_ids']) for q in stream]
    rates=[(len(q['token_ids'])-1)*1000/(q['elapsed_ms']-q['ttft_ms']) for q in stream
        if len(q['token_ids'])>=48 and q.get('ttft_ms') is not None and q['elapsed_ms']>q['ttft_ms']]
    return dict(questions=len(rows),events=len(reqs),generated_requests=len(stream),logged_tokens=sum(lengths),
        p50_len=pct(lengths,.5),p95_len=pct(lengths,.95),ttft_observed=len(ttfts),ttft_p50_ms=pct(ttfts,.5),
        ttft_p95_ms=pct(ttfts,.95),over_47_tokens=len(rates),long_request_tps_p10=pct(rates,.10),long_request_tps_p50=pct(rates,.5))
def profile(tag):
    assert re.fullmatch('[a-z0-9_]+',tag)
    d=ROOT/tag
    assert (d/'exit').read_text().startswith('done 0 ')
    run=json.loads((d/'dev28/dev_v41_run.json').read_text())
    assert run['split']=='dev' and run['concurrency']==4 and run['calib_requests']==run['locked_holdout_requests']==0
    s=json.loads((d/'dev28/dev_v41_summary.json').read_text())
    assert s['snapshot']=='local_bank_sha256' and s['total']==448
    rows=list(map(json.loads,(d/'dev28/dev_v41_details.jsonl').open()))
    assert len(rows)==len(set(row['id'] for row in rows))==448
    primary=[r for r in rows if r['kind']!='object']
    assert len(primary)==392
    return dict(questions=aggregate(primary),by_kind={k:aggregate([r for r in primary if r['kind']==k]) for k in sorted(set(r['kind'] for r in primary))},
                all_448=aggregate(rows),startup_s=run['startup_s'],dev_http_requests=run['dev_model_requests'],wall_s=run['inference_seconds'],points=s['final_points'])
if __name__=='__main__':
    assert re.fullmatch('streams[0-9]+.json',sys.argv[1])
    result={tag:profile(tag) for tag in sys.argv[2:]}
    with (ROOT/'summaries'/sys.argv[1]).open('x') as f:
        json.dump(dict(runs=result,rate='Client token IDs per second after first token on each completed generation with >=48 tokens. No estimate of peak hardware capacity. HTTP request totals include all Dev items. Wall clock includes server startup, warmup, cancellation and cleanup.'),f,indent=2)
    for k,v in result.items():print(k,v['questions'],v['by_kind']['code']['logged_tokens'],v['dev_http_requests'])
