from grade import *
lines=['# W96 · Official Dev 28 · 2026-12-27','',
'Each row covers 392 distinct Dev questions. Code and Cast weigh 30 each, other subjects 20 each. Subject cells show Strict / Clean correct out of 56. Only correct earns credit.','',
'|Model and input|ARC|Picture|Poem|Riddle|Math|Code|Cast|Correct /392|Strict /160|Clean /160|',
'|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
stats=[]
for n,label,full in [('direct','4B Base direct',True),('cot','4B Base CoT',True),('off','35B Q4 OFF',True),('on','35B Q4 ON historical masked Cast',False),('on','35B Q4 ON historical full Cast',True)]:
 z=list(map(json.loads,Path(n+'.graded.jsonl').read_bytes().splitlines()))
 if n=='on':z=[r for r in z if r['kind']!='cast' or r['id'].endswith('#full')==full]
 assert len(z)==392 and {r['id'].split('#')[0] for r in z}==set(q)
 a=[[sum(r['kind']==k and r[g]=='correct' for r in z) for k in 'arc picture poem riddle math code cast'.split()] for g in ['strict','clean']]
 scores=[sum(x*y for x,y in zip(b,[20]*5+[30]*2))/56 for b in a]
 lines.append('|'+label+'|'+'|'.join(f'{x}/{y}' for x,y in zip(*a))+'|%d/%d|%.6f|%.6f|'%(sum(a[0]),sum(a[1]),*scores))
 if n!='on':stats.append(f"{label} {sum(r['finish']=='length' for r in z)}")
lines+=['','## Protocol','',
'W89 IDs and SHA-256 checked Dev banks only. Calib 0, Holdout 0, Object 0. Original prompt and original image wherever supplied, including ARC. Base CoT appends “请先逐步推理，最后按原题要求给出答案。” All new calls use temperature 0, max_tokens 4096 and chat_template_kwargs.enable_thinking=false. Output cap hits included in scores — '+', '.join(stats)+'.',
'',
'Strict uses the W89 ev.grade SHA-256 d0bca34973ce8da67ef76c6cb2e9e1e1bf536cea7f097d1f9d3084c747a9e652 and SandboxPool from pre_clean_w88_backup/runtime_v10. Clean runs the archived qwen4_35b_probe text and vision extractors before the same grader. Historical ON responses use the original think-tag removal for Strict. All 56 #full images match Dev originals byte-for-byte. ON used text-only ARC and its own token budgets, so ON/OFF differences cannot be attributed solely to thinking.',
'',
'L40 discovery found lmfs-v5/base (W90 Base), no separate Chat checkpoint or Q4 weights found. /data/lmfs2026 absent. Base uses its bundled template with zero LoRAs on GPU 1, vLLM 0.35.0 BF16, 8192 context. W90 used a raw template and different harness. Dual 3090 via n100 served qengine qwen4-35b-a3b on localhost 18080. Uncensored Q4 attribution follows deployment history, with no live weight hash verification.',
'',
'[Checkpoints, regraded history and scripts](w96_local_baselines/)']
Path('../v10_w96_local_baselines_dev28.md').write_text('\n'.join(lines)+'\n','utf8')
with Path('../v10_w96_local_baselines_dev28.md').open('a',encoding='utf8') as out:
 print("""
CoT Strict zero was verified against 392 responses. There were 223 wrong and 169 review, including 56 matrix format failures, 56 syntax failures and 55 number format failures. Strict grades the whole response including visible reasoning. Clean recovered 105 correct.

## Cleanup

L40 GPU 1 only, 237.12 GiB available before launch (248641592 KiB). Loopback proxy bypass fixed before inference. 784 HTTP 200 completions. API 973281 and engine 974234 gone, port 18092 bind passed. GPU returned to 17 MiB baseline immediately after exit, then 2252 MiB total on a later shared-device check. W96 owns 0 MiB. Python resource_tracker warned about one semaphore on shutdown.

Dual 3090 used the existing API only. W96 owns 0 MiB, both GPUs idle at final check, existing service healthy and resident at 23416 / 23404 MiB. All three new JSONL hashes matched remote copies. Remote W96 temporary files removed.
""",file=out)
