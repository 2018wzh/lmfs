"""CPU-only dataset admission and token length report."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from train_lora import MODEL, data_files, prepare
from contracts.validate_dataset import load_eval_fingerprints, validate_record


def distribution(values):
    if not values:
        return {}
    values = sorted(values)
    return {f'P{p}': values[math.ceil(len(values)*p/100)-1] for p in (50,95,99)} | {'MAX': values[-1]}


def run(source, model, out, max_length=8192):
    from transformers import AutoProcessor
    from PIL import Image
    import os
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    root = source if source.is_dir() else source.parent
    fingerprints = load_eval_fingerprints()
    prompt_hashes, image_hashes, ngrams = fingerprints
    seen_ids, seen_pt = set(), set()
    errors, overlong, files = [], [], {}
    counts = {key: Counter() for key in ('kind','prefix')}
    lengths = {key: [] for key in ('prompt','visual','target','total')}
    image_count = decoded = total = 0
    image_token = processor.tokenizer.convert_tokens_to_ids('<|image_pad|>')
    for path in data_files(source):
        local = {key: Counter() for key in counts}
        count = 0
        with path.open(encoding='utf8') as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                total += 1
                count += 1
                rid = f'{path.name}:{line_no}'
                try:
                    row = json.loads(line)
                    rid = row.get('id',rid)
                    for key in counts:
                        counts[key][str(row.get(key,''))] += 1
                        local[key][str(row.get(key,''))] += 1
                    problems = validate_record(row,line_no,root,prompt_hashes,ngrams,seen_ids,seen_pt,eval_image_hashes=image_hashes)
                    errors.extend({'id':rid,'stage':'validation','error':e} for e in problems)
                    if row.get('image'):
                        image_count += 1
                        with Image.open(root / row['image']) as image:
                            image.convert('RGB').load()
                        decoded += 1
                    inputs, labels, _ = prepare(row,processor,'cpu',2**31-1,False,root)
                    target = int((labels != -100).sum())
                    visual = int((inputs['input_ids'] == image_token).sum())
                    metrics = {'total':labels.numel(),'target':target,'visual':visual,'prompt':labels.numel()-target}
                    for key,value in metrics.items():
                        lengths[key].append(value)
                    if metrics['total'] > max_length:
                        overlong.append({'id':rid,**metrics})
                except Exception as exc:
                    errors.append({'id':rid,'stage':'processing','error':f'{type(exc).__name__}: {exc}'})
        files[path.name] = {'count':count,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),**{k:dict(v) for k,v in local.items()}}
        print(f'{path.name}: {count}, cumulative {total}, errors {len(errors)}',flush=True)
    result = {'processor':type(processor).__name__,'total':total,'files':files,**{k:dict(v) for k,v in counts.items()},
              'token_distributions':{k:distribution(v) for k,v in lengths.items()},'tokenized':len(lengths['total']),
              'image_count':image_count,'decoded_images':decoded,'image_decode_rate':decoded/image_count if image_count else None,
              'validation_errors':sum(e['stage']=='validation' for e in errors),
              'leakage_errors':sum('LEAKAGE' in e['error'] for e in errors),
              'errors':errors,'overlong':overlong,'max_length':max_length,
              'token_definition':'prompt includes visual placeholders; target includes EOS; total = prompt + target'}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    return int(bool(errors or overlong))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--model',default=MODEL)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--max-length',type=int,default=8192)
    args = parser.parse_args()
    raise SystemExit(run(args.data,args.model,args.out,args.max_length))
