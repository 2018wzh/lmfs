import argparse
import asyncio
import hashlib
import inspect
import json
import math
import uuid
import sys
from datetime import datetime,timezone
from pathlib import Path
from .client import Transport,endpoint,scrub
from .engine import ROOT, KINDS, agent_class,plan,trial
from .report import summarize


def options(argv=None):
    p=argparse.ArgumentParser(description="单题评测，默认离线预检。显式传 --live 才运行 Agent 和模型。")
    p.add_argument('--banks',nargs='+',default=['01'])
    p.add_argument('--kinds',nargs='+',choices=KINDS,default=list(KINDS[:-1]))
    p.add_argument('--human-object',action='store_true')
    p.add_argument('--provider',choices=['ecnu','local'],default='ecnu')
    p.add_argument('--url',help="local 模式本机兼容端点，含 /v1")
    p.add_argument('--model')
    p.add_argument('--agent',default='direct',help='direct 或 examples.student_agent:StudentAgent')
    p.add_argument('--mode',choices=['answer','policy'],default='answer')
    p.add_argument('--draw',choices=['all','match'],default='all')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--hints',choices=['none','always','paired'],default='none')
    p.add_argument('--help-if-free',action='store_true')
    p.add_argument('--cast-sweep',action='store_true')
    p.add_argument('--limit',type=int)
    p.add_argument('--temperature',type=float)
    p.add_argument('--max-tokens',type=int)
    p.add_argument('--thinking',action='store_true')
    p.add_argument('--ceiling',type=float,default=60.,help='诊断等待上限秒，晚答仍记录（默认 60）')
    p.add_argument('--max-requests',type=int,default=40)
    p.add_argument('--docker',action='store_true',help='用已配置的 Docker 执行代码题，默认人工复核')
    p.add_argument('--live',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--summary',type=Path,help='仅从已有运行目录重算')
    p.add_argument('--reviews',type=Path)
    a=p.parse_args(argv)
    if a.summary:
        if a.live:p.error('复核不需要 --live')
        return a
    if a.reviews:p.error('请指定 --summary')
    if len(set(a.banks))!=len(a.banks):p.error('题库不能重复')
    if (a.limit is not None and a.limit<1) or (a.max_tokens is not None and a.max_tokens<1) or a.max_requests<1 or not math.isfinite(a.ceiling) or a.ceiling<=0:p.error('数值上限必须为正')
    if a.temperature is not None and not 0<=a.temperature<=2:p.error('temperature 必须在 0–2')
    if a.provider=='local' and a.thinking:p.error('本地推理模式需在服务端配置')
    if a.mode=='policy' and (a.cast_sweep or a.hints!='none'):p.error('policy 由 Agent 自行求助，不能指定提示或开格数')
    if a.mode!='policy' and a.help_if_free:p.error('--help-if-free 仅用于 policy')
    if a.limit and ((a.hints=='paired' and a.limit%2) or (a.cast_sweep and a.limit%4)):
        p.error('--limit 在 paired 下须为 2 的倍数、在 cast-sweep 下须为 4 的倍数')
    if a.cast_sweep and (a.kinds!=['cast'] or a.hints!='none'):p.error('请单独指定 --kinds cast --cast-sweep')
    if ('object' in a.kinds or a.human_object) and not (a.human_object and a.kinds==['object'] and a.hints=='none'):
        p.error('猜物须单独运行 --kinds object --human-object，需真人裁判与对手')
    if a.agent=='direct' and a.mode=='policy':p.error('测完整策略请用 --agent examples.student_agent:StudentAgent')
    if any(not n or not n[0].isalnum() or not n.replace('_','').replace('-','').isalnum() for n in a.banks):
        p.error("题库名使用字母数字、连字符或下划线")
    a.model=a.model or ('ecnu-max' if a.provider=='ecnu' else 'team-model')
    return a


def save(out,data):
    (out/'run.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str),encoding='utf8')


async def run(a,transport=None):
    if a.summary:
        with (a.summary/'predictions.jsonl').open(encoding='utf8') as stream:
            records=[json.loads(x) for x in stream if x.strip()]
        summarize(a.summary,records,a.reviews)
        print('已更新',a.summary)
        return
    url,_=endpoint(a)
    jobs=list(plan(a))[:a.limit]
    if not jobs:raise ValueError('未选中题目')
    print(a.provider,a.model,a.agent,a.mode, len(jobs),'trials | cap',a.max_requests,'requests')
    if a.max_requests<len(jobs):
        warning=f'请求上限 {a.max_requests} 小于题数 {len(jobs)}，请提高 --max-requests 或减少 --limit'
        if a.live:raise ValueError(warning+'，未发请求')
        print('警告',warning)
    if a.agent!='direct' or a.human_object:
        print('策略或多轮交互每题可能调用多次。请求额度用尽会中止并保留已完成记录。')
    if not a.live:
        print('预检完成，未调用模型。',', '.join(f'{b}-{s:02}-{h}' for b,s,_,h,_ in jobs[:8]))
        return
    cls=agent_class(a.agent)
    start=datetime.now(timezone.utc)
    out=a.out or ROOT/'results'/start.strftime('eval-%Y%m%dT%H%M%S-%fZ')
    if out.exists():raise ValueError('输出目录已存在，请指定全新目录')
    api=Transport(a,out,transport)
    rows=[]
    meta={**vars(a),'url':url,'planned':len(jobs),'started_utc':start.isoformat(),'run_id':uuid.uuid4().hex,
          'agent_sha256':hashlib.sha256(Path(inspect.getfile(cls)).read_bytes()).hexdigest(),
          'status':'running','out':str(out)}
    created=False
    try:
        out.mkdir(mode=0o700,parents=True,exist_ok=False)
        created=True
        save(out,meta)
        print('结果目录',out,flush=True)
        with (out/'predictions.jsonl').open('x',encoding='utf8') as f:
            for job in jobs:
                if api.total>=a.max_requests:
                    api.fatal='request_cap'
                    break
                r=scrub(await trial(a,job,api,cls),api.key)
                r['run_id']=meta['run_id']
                f.write(json.dumps(r,ensure_ascii=False)+'\n')
                f.flush()
                # Keep judge-only material out of agent inputs and HTTP records.
                with (out/'judge_only.jsonl').open('a',encoding='utf8') as jf:
                    jf.write(json.dumps(dict(run_id=meta['run_id'],id=r['id'],prompt=job[4].prompt,
                             hint=job[4].hint if r['helped'] else '',reference=job[4].reference,
                             answer=r['answer'],status=r['status'],reason=r['reason']),ensure_ascii=False)+'\n')
                rows.append(r)
                print(r['id'],r['status'],r['reason'],'late' if r['late'] else '',flush=True)
                if api.fatal:break
        meta['status']=api.fatal or ('partial' if len(rows)!=len(jobs) else
                          'complete_with_errors' if any(r['status']=='error' for r in rows) else 'complete')
    finally:
        await api.client.aclose()
        if created and (out/'run.json').exists():
            meta.update(requests=api.total,finished_utc=datetime.now(timezone.utc).isoformat(),recorded=len(rows))
            if meta['status']=='running':meta['status']='interrupted'
            save(out,meta)
            if rows:summarize(out,rows)
    if api.fatal or any(r['status']=='error' for r in rows):
        raise RuntimeError('有错误或未完成，请检查 run.json 和 errors.jsonl')
    return rows


if __name__=='__main__':
    try:
        asyncio.run(run(options()))
    except (ValueError,RuntimeError,OSError,ImportError,AttributeError) as e:
        sys.exit(str(e))
