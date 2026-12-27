"""Conservative per-instance vLLM sizing. Does not reserve a GPU or assert tenancy."""
from __future__ import annotations
import math,os
TARGET_MIB=16*1024
DEFAULT_QUOTA_BYTES=20_000_000_000

def configure(argv,total_mib,*,quota_bytes=DEFAULT_QUOTA_BYTES,active=4,chunk=4096):
    if not 2<=int(active)<=4 or int(chunk) not in (2048,4096,8192):
        raise ValueError("Unverified batch profile")
    total_mib=int(total_mib)
    if total_mib<17000 or quota_bytes<19_000_000_000:
        raise ValueError('Less than the tested memory budget')
    limit=min(TARGET_MIB,int(quota_bytes)//2**20-2048,total_mib-1792)
    args=list(argv)
    if '--kv-cache-memory-bytes' in args or '--kv-cache-memory' in args:
        raise ValueError('A fixed KV allocation overrides automatic memory sizing')
    if args.count('--gpu-memory-utilization')!=1 or args[args.index('--max-model-len')+1]!='8192':
        raise ValueError('Unexpected inherited vLLM configuration')
    if any(k in args for k in ['--max-num-seqs','--max-num-batched-tokens','--no-enable-chunked-prefill']):
        raise ValueError('Duplicate or incompatible scheduler setting')
    ratio=math.floor(limit*1000000/total_mib)/1000000
    args[args.index('--gpu-memory-utilization')+1]=f'{ratio:.6f}'
    args+=['--max-num-seqs',str(active),'--max-num-batched-tokens',str(chunk)]
    if '--enable-chunked-prefill' not in args:args.append('--enable-chunked-prefill')
    return args,dict(total_mib=total_mib,nominal_budget_mib=limit,quota_bytes=int(quota_bytes),
                     fraction=ratio,max_sequences=active,max_batch_tokens=chunk,context=8192)
def from_environment(argv,total_mib):
    if os.getenv('LMFS_SHARED')!='1':return list(argv),None
    return configure(argv,total_mib,active=int(os.getenv('LMFS_MAX_ACTIVE','4')),
                     quota_bytes=int(os.getenv('LMFS_QUOTA_BYTES',str(DEFAULT_QUOTA_BYTES))),
                     chunk=int(os.getenv('LMFS_BATCH_TOKENS','4096')))
