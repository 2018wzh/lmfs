"""Frozen Dev-only zero-training evaluator with public solver inputs and offline judging."""
from __future__ import annotations
import argparse
import asyncio
import ast
import base64
import io
import hashlib
import json
import math
import re
import socket
import statistics
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict, dataclass, field
from decimal import Decimal, InvalidOperation
from enum import Enum
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from contracts import prompt_protocol as pp
from contracts.build_split_manifest import read_cards
from harness.arc_cpu_solver import solve_arc_cpu
from harness.math_guard import resolve_math_conflict
from harness.sandbox import SandboxPool, check_ast_compliance
from serving.backend import GenerationRequest, VLLMBackend, IMAGE_MARKER
from serving.launch_vllm import MODEL, TEMPLATE, Server, command, gpu_mib

WEIGHTS = dict(arc=20, picture=20, poem=20, riddle=20, math=20, code=30, cast=30)


class ERROR_TAGS(str, Enum):
    EMPTY_OUTPUT="EMPTY_OUTPUT"
    THINK_OVERFLOW="THINK_OVERFLOW"
    TOKEN_LIMIT="TOKEN_LIMIT"
    FORMAT_INVALID="FORMAT_INVALID"
    REPETITION="REPETITION"
    LENGTH_MISMATCH="LENGTH_MISMATCH"
    WRONG_CHOICE="WRONG_CHOICE"
    CANDIDATE_MISSING="CANDIDATE_MISSING"
    GRID_SHAPE_ERROR="GRID_SHAPE_ERROR"
    GRID_VALUE_ERROR="GRID_VALUE_ERROR"
    PROGRAM_SYNTAX="PROGRAM_SYNTAX"
    PROGRAM_RUNTIME="PROGRAM_RUNTIME"
    TEST_FAILURE="TEST_FAILURE"
    CALC_ERROR="CALC_ERROR"
    VERIFIER_REGRESSION="VERIFIER_REGRESSION"
    TIMEOUT="TIMEOUT"
    BACKEND_ERROR="BACKEND_ERROR"
    NEEDS_REVIEW="NEEDS_REVIEW"
    WRONG_ANSWER="WRONG_ANSWER"


@dataclass(frozen=True, slots=True)
class PublicQuestion:
    id: str
    kind: str
    prompt: str
    image: str | None


@dataclass
class Submission:
    id: str
    kind: str
    fast: str = ""
    final: str = ""
    fast_ms: float = 0
    final_ms: float = 0
    diagnostics: dict = field(default_factory=dict)
    requests: list = field(default_factory=list)
    error_tags: list = field(default_factory=list)

    def tag(self, tag):
        if tag.value not in self.error_tags:
            self.error_tags.append(tag.value)


def require_dev(split):
    if split != "dev":
        raise ValueError("Only the frozen dev split may call the model")


def read_dev(split, manifest_path, banks):
    require_dev(split)
    manifest=json.loads(manifest_path.read_text(encoding="utf8"))
    ids=manifest["splits"]["dev"]
    if len(ids)!=28 or len(set(ids))!=28 or set(ids)&(set(manifest["splits"]["calib"])|set(manifest["splits"]["locked_holdout"])):
        raise ValueError("Invalid Dev membership")
    if manifest["seed"]!=20261221:
        raise ValueError("Unexpected split seed")
    if any(not re.fullmatch(r"\d{2}",i) for i in ids):
        raise ValueError("Invalid bank ID")
    for bank in ids:
        cards=read_cards(banks/bank/"cards.json",manifest["remote_bank_sha256"][bank])
        if Counter(c["kind"] for c in cards)!=dict.fromkeys(pp.VALID_KINDS,2):
            raise ValueError("Invalid Dev bank composition")
        for pos,card in enumerate(cards,1):
            yield f"bank-{bank}-{pos:02d}", card


def public_questions(split, manifest, banks):
    return [PublicQuestion(i,c["kind"],c["prompt"],c["image"] or None)
            for i,c in read_dev(split,manifest,banks)]


def clean(text):
    s=text.strip()
    if "</think>" in s:
        s=s.rsplit("</think>",1)[1].strip()
    if "<think>" in s:
        return ""
    return re.sub(r"^答案[：:]\s*","",s).strip()


def numeric(text):
    s=clean(text).replace("−","-").strip()
    if re.fullmatch(r"[-+]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)",s):
        return s
    return ""


_POEM_RERANK_TEMPS=(0.25,0.45,0.65)
_POEM_RERANK_HINTS=(
    "\n严格只输出{n}个缺失汉字，按原顺序。",
    "\n请仅填写缺失的{n}个汉字，不要标点或解释。",
    "\n直接依次写出空缺处的{n}个汉字。",
)


def arc_examples(prompt):
    decoder=json.JSONDecoder()
    pairs=[]
    for match in re.finditer(r"--Example \d+--\s*INPUT:\s*",prompt):
        inp,used=decoder.raw_decode(prompt[match.end():])
        tail=prompt[match.end()+used:]
        output=re.match(r"\s*OUTPUT:\s*",tail)
        if not output:
            raise ValueError("Missing public ARC output")
        out,_=decoder.raw_decode(tail[output.end():])
        pairs.append((inp,out))
    test=re.search(r"--Test Input--\s*",prompt)
    if not pairs or not test:
        raise ValueError("Missing public ARC examples")
    inp,_=decoder.raw_decode(prompt[test.end():])
    for grid in [inp,*[g for pair in pairs for g in pair]]:
        pp.grid_to_compact(grid)
    return pairs,inp


def predicted_grid_shape(pairs,test):
    shape=lambda g:(len(g),len(g[0]))
    outputs={shape(y) for _,y in pairs}
    if all(shape(x)==shape(y) for x,y in pairs):
        h,w=shape(test)
    elif len(outputs)==1:
        h,w=next(iter(outputs))
    else:
        return None
    return h,w


def grid_regex(pairs,test):
    shape=predicted_grid_shape(pairs,test)
    if shape is None:
        return r"[0-9]{1,30}(?:\n[0-9]{1,30}){0,29}"
    h,w=shape
    return rf"[0-9]{{{w}}}(?:\n[0-9]{{{w}}}){{{h-1}}}"


def grid_budget(pairs,test):
    shape=predicted_grid_shape(pairs,test)
    if shape is None:return 1024
    h,w=shape
    return min(1024,h*w+h+16)


def decode_image(image):
    return Image.open(io.BytesIO(base64.b64decode(image.split(",",1)[1])))


def cast_mask(question_id,image):
    first=int.from_bytes(hashlib.sha256(question_id.encode()).digest(),"big")%9+1
    tiles=[first,5 if first!=5 else 2]
    im=decode_image(image)
    w,h=im.size
    out=Image.new("RGB",im.size,pp.CAST_MASK_HEX)
    for k in tiles:
        r,c=divmod(k-1,3)
        box=(c*w//3,r*h//3,(c+1)*w//3,(r+1)*h//3)
        out.paste(im.crop(box),box)
    buf=io.BytesIO();out.save(buf,"PNG")
    data=buf.getvalue()
    return "data:image/png;base64,"+base64.b64encode(data).decode(),tiles,hashlib.sha256(data).hexdigest()


def inspect_cast_sources(questions):
    count=0;masked=[]
    for q in questions:
        if q.kind!="cast":continue
        count+=1;im=decode_image(q.image).convert("RGB");w,h=im.size
        for k in range(9):
            r,c=divmod(k,3)
            if im.crop((c*w//3,r*h//3,(c+1)*w//3,(r+1)*h//3)).getextrema()==tuple((v,v) for v in pp.CAST_MASK_RGB):
                masked.append((q.id,k+1))
    if masked:raise ValueError(f"Source has official masked tiles: {masked}")
    return {"cast_images":count,"uniform_mask_tiles":masked}


def output_flags(raw,cleaned):
    return {"raw_empty":not raw.strip(),"think_overflow":raw.rfind("<think>")>raw.rfind("</think>"),"clean_empty":not cleaned.strip()}



class Solver:
    """Accepts only public question fields; reference grading is a separate phase."""
    def __init__(self, backend, sandbox, processor, max_model_len=8192, use_w7c_guards=False, enable_arc_cpu_solver=False):
        self.backend,self.sandbox=backend,sandbox
        self.processor,self.max_model_len=processor,max_model_len
        self.use_w7c_guards=bool(use_w7c_guards)
        self.enable_arc_cpu_solver=bool(enable_arc_cpu_solver)

    def checked_budget(self,prompt,max_tokens,image=None):
        if image is None:
            count=len(self.backend.tokenizer.encode(prompt,add_special_tokens=False))
        else:
            inputs=self.processor(text=[IMAGE_MARKER+prompt.removeprefix(IMAGE_MARKER)],images=[decode_image(image)],add_special_tokens=False)
            count=len(inputs["input_ids"][0])
        return count,max(0,min(max_tokens,self.max_model_len-count))

    async def solve(self, q: PublicQuestion):
        start=time.perf_counter()
        sub=Submission(q.id,q.kind)
        def elapsed():return (time.perf_counter()-start)*1000
        async def generate(name,prompt,max_tokens,image=None,regex=None,preserve_indent=False):
            try:
                count,budget=await asyncio.to_thread(self.checked_budget,prompt,max_tokens,image)
                if budget<=0:
                    sub.requests.append({"stage":name,"error":"ContextLimit","prompt_tokens":count,"max_tokens":budget})
                    sub.tag(ERROR_TAGS.TOKEN_LIMIT)
                    return ""
                r=await self.backend.generate(GenerationRequest(prompt,image,budget,regex))
                cleaned=clean(r.text)
                flags=output_flags(r.text,cleaned)
                sub.requests.append({"stage":name,**asdict(r),"prompt_tokens":count,"max_tokens":budget,**flags})
                if name=="fast" and flags["think_overflow"]:sub.tag(ERROR_TAGS.THINK_OVERFLOW)
                if r.finish_reason=="length" and max_tokens!=1:sub.tag(ERROR_TAGS.TOKEN_LIMIT)
                if preserve_indent and cleaned:
                    raw=r.text.rsplit("</think>",1)[-1]
                    return raw.strip("\r\n")
                return cleaned
            except asyncio.TimeoutError:
                sub.tag(ERROR_TAGS.TIMEOUT)
            except Exception as exc:
                import httpx
                sub.tag(ERROR_TAGS.TIMEOUT if isinstance(exc,httpx.TimeoutException) else ERROR_TAGS.BACKEND_ERROR)
                sub.requests.append({"stage":name,"error":type(exc).__name__,"message":str(exc)[:500]})
            return ""
        def fast(answer):
            sub.fast=sub.final=answer
            sub.fast_ms=elapsed()

        try:
            kind=q.kind
            if kind=="cast":
                names=pp.parse_cast_candidates(q.prompt)
                prompt=pp.build_cast_prompt(q.prompt)
                masked,tiles,mask_hash=cast_mask(q.id,q.image)
                sub.diagnostics.update(visible_tiles=tiles,masked_image_sha256=mask_hash)
                for stage,image in (("two_tiles",masked),("full_image",q.image)):
                    count,budget=await asyncio.to_thread(self.checked_budget,prompt,1,image)
                    if budget!=1:raise ValueError("CAST prompt exceeds model context")
                    scores=await self.backend.score(prompt,pp.QWEN35_TOKEN_IDS["cast"],image)
                    sub.requests.append({"stage":stage,"prompt_tokens":count,"max_tokens":1,"elapsed_ms":scores.elapsed_ms})
                    if stage=="two_tiles":
                        sub.diagnostics["choice_scores"]=asdict(scores)
                        fast(names[scores.top1-32])
                    else:
                        sub.diagnostics["cast_full_image_control"]={"answer":names[scores.top1-32],"choice_scores":asdict(scores)}
                # The full-image score is a diagnostic control, outside Fast/Final latency.
                sub.final_ms=sub.fast_ms
            elif kind=="arc":
                pairs,test=arc_examples(q.prompt)
                raw=await generate("fast",pp.build_arc_grid_prompt(q.prompt),grid_budget(pairs,test),regex=grid_regex(pairs,test))
                try:fast(pp.grid_to_official_json(pp.compact_to_grid(raw)))
                except (ValueError,TypeError):
                    fast("")
                    sub.tag(ERROR_TAGS.GRID_SHAPE_ERROR)
                cpu_solved=False
                if self.enable_arc_cpu_solver:
                    cpu_res=await asyncio.to_thread(solve_arc_cpu,pairs,test,budget_ms=50.0)
                    if cpu_res is not None:
                        try:
                            sub.final=pp.grid_to_official_json(pp.compact_to_grid(pp.grid_to_compact(cpu_res["output"])))
                            sub.diagnostics["arc_cpu_solver"]={"rule":cpu_res.get("rule"),"elapsed_ms":cpu_res.get("elapsed_ms")}
                            cpu_solved=True
                        except (KeyError,ValueError,TypeError):
                            pass
                feedback=""
                for attempt in ([] if cpu_solved else range(2)):
                    program=pp.strip_markdown_fences(await generate("program",pp.build_arc_program_prompt(q.prompt)+feedback,256))
                    violation=check_ast_compliance(program)
                    if violation or not program:
                        sub.tag(ERROR_TAGS.PROGRAM_SYNTAX)
                        feedback="\n修复语法或导入错误，仅输出完整 transform 函数。"
                        sub.diagnostics.setdefault("programs",[]).append({"ast_error":violation or "empty"})
                        continue
                    result=await asyncio.to_thread(self.sandbox.run_arc_program,program,pairs,test,2.0)
                    sub.diagnostics.setdefault("programs",[]).append(result)
                    if result.get("status")=="done" and result.get("passed")==len(pairs):
                        try:
                            sub.final=pp.grid_to_official_json(pp.compact_to_grid(pp.grid_to_compact(result["test_output"])))
                            break
                        except (ValueError,TypeError):sub.tag(ERROR_TAGS.GRID_VALUE_ERROR)
                    elif result.get("status")=="timeout":sub.tag(ERROR_TAGS.TIMEOUT)
                    elif result.get("first_failure") is not None:sub.tag(ERROR_TAGS.TEST_FAILURE)
                    else:sub.tag(ERROR_TAGS.PROGRAM_RUNTIME)
                    feedback="\n此前程序没有通过全部公开训练样例，请修复，仅输出完整 transform 函数。"
            elif kind=="code":
                prompt=pp.build_code_prompt(q.prompt)
                if self.use_w7c_guards:
                    raw_code=await generate("fast",prompt,384,preserve_indent=True)
                    source,raw_ast_valid,submitted_ast_valid=pp.extract_code_submission_with_meta(raw_code,q.prompt)
                    fast(source)
                    violation="SyntaxError in raw function body" if not raw_ast_valid else (check_ast_compliance(source) if source else "Empty output")
                    sub.diagnostics.update(fast_ast_error=violation,raw_ast_valid=raw_ast_valid,submitted_ast_valid=submitted_ast_valid)
                    if violation or not raw_ast_valid:
                        sub.tag(ERROR_TAGS.PROGRAM_SYNTAX)
                        rep_raw=await generate("repair",prompt+"\n此前代码：\n"+source+"\n错误："+(violation or "SyntaxError")+"\n修复并只输出完整 Python 源码。",384,preserve_indent=True)
                        repair,rep_raw_ok,rep_sub_ok=pp.extract_code_submission_with_meta(rep_raw,q.prompt)
                        repair_error="SyntaxError in repaired function body" if not rep_raw_ok else (check_ast_compliance(repair) if repair else "Empty output")
                        sub.diagnostics.update(repair_ast_error=repair_error,repair_raw_ast_valid=rep_raw_ok,repair_submitted_ast_valid=rep_sub_ok)
                        if repair and rep_raw_ok and not repair_error:sub.final=repair
                else:
                    source=pp.extract_code_submission(await generate("fast",prompt,384,preserve_indent=True),q.prompt)
                    fast(source)
                    violation=check_ast_compliance(source) if source else "Empty output"
                    sub.diagnostics["fast_ast_error"]=violation
                    if violation:
                        sub.tag(ERROR_TAGS.PROGRAM_SYNTAX)
                        repair=pp.extract_code_submission(await generate("repair",prompt+"\n此前代码：\n"+source+"\n错误："+violation+"\n修复并只输出完整 Python 源码。",384,preserve_indent=True),q.prompt)
                        repair_error=check_ast_compliance(repair) if repair else "Empty output"
                        sub.diagnostics["repair_ast_error"]=repair_error
                        if repair and not repair_error:sub.final=repair
            elif kind=="math":
                raw=await generate("fast","[MATH]\n"+q.prompt,32,q.image)
                fast(numeric(raw))
                if not sub.fast:sub.tag(ERROR_TAGS.FORMAT_INVALID)
                calc=pp.strip_markdown_fences(await generate("calc",pp.build_math_calc_prompt(q.prompt),160,q.image))
                result=await asyncio.to_thread(self.sandbox.eval_math_calc,calc,2.0) if calc else {"status":"failed","error":"empty"}
                sub.diagnostics["calc"]=result
                value=numeric(str(result.get("result",""))) if result.get("status")=="done" else ""
                sub.diagnostics.update(fast_numeric=sub.fast,calc_numeric=value,fast_vs_calc_disagree=bool(sub.fast and value and Decimal(sub.fast)!=Decimal(value)))
                if self.use_w7c_guards:
                    if value:
                        chosen, decision, _conf = resolve_math_conflict(q.prompt, sub.fast, calc, value)
                        sub.final = chosen
                        sub.diagnostics["math_verify_decision"] = decision
                    else:
                        sub.tag(ERROR_TAGS.CALC_ERROR)
                        sub.diagnostics["math_verify_decision"] = "keep_fast_invalid_calc"
                else:
                    if value:sub.final=value
                    else:sub.tag(ERROR_TAGS.CALC_ERROR)
            elif kind=="poem":
                prompt=pp.build_poem_prompt(q.prompt)
                missing=pp.extract_poem_skeleton(q.prompt).missing_count
                cap=min(512,max(24,missing*3))
                raw=await generate("fast",prompt,cap)
                sub.diagnostics["missing_chars"]=missing
                def restore(s):
                    try:return pp.reconstruct_poem(q.prompt,s)
                    except ValueError:return ""
                fast(restore(raw))
                if not sub.fast:
                    sub.tag(ERROR_TAGS.LENGTH_MISMATCH)
                    if self.use_w7c_guards:
                        valid_cands=[]
                        seen=set()
                        for temp,hint_tpl in zip(_POEM_RERANK_TEMPS,_POEM_RERANK_HINTS):
                            retry=await generate("repair",prompt+hint_tpl.format(n=missing),cap)
                            restored=restore(retry)
                            if restored and restored not in seen:
                                seen.add(restored)
                                valid_cands.append((restored,pp.strip_non_cjk(retry),temp))
                        sub.diagnostics["poem_rerank_valid_count"]=len(valid_cands)
                        if len(valid_cands)==1:
                            sub.final=valid_cands[0][0]
                            sub.diagnostics["poem_verify_decision"]="repair_single_valid"
                        elif len(valid_cands)>=2:
                            chosen_restored=valid_cands[0][0]
                            if getattr(self.backend,"tokenizer",None) is not None and hasattr(self.backend,"score_continuation"):
                                try:
                                    scored=await self.backend.score_continuation(
                                        [prompt]*len(valid_cands),
                                        [chars for _,chars,_ in valid_cands],
                                    )
                                    if scored is not None and len(scored.sequences)==len(valid_cands):
                                        idx=max(range(len(valid_cands)),key=lambda i:scored.sequences[i].total_logprob)
                                        chosen_restored=valid_cands[idx][0]
                                        sub.diagnostics["poem_verify_decision"]="rerank_logprob"
                                except Exception:
                                    sub.diagnostics["poem_verify_decision"]="rerank_fallback_first"
                            else:
                                sub.diagnostics["poem_verify_decision"]="rerank_fallback_first"
                            sub.final=chosen_restored
                    else:
                        retry=await generate("repair",prompt+f"\n严格只输出{missing}个缺失汉字，按原顺序。",cap)
                        sub.final=restore(retry)
                    if not sub.final:sub.tag(ERROR_TAGS.LENGTH_MISMATCH)
            elif kind in ("riddle","picture"):
                prompt=getattr(pp,"build_"+kind+"_prompt")(q.prompt)+"\n只输出最简答案。"
                raw=await generate("fast",prompt,32,q.image)
                fast(raw.splitlines()[0].strip() if raw else "")
                if not sub.fast or ERROR_TAGS.THINK_OVERFLOW.value in sub.error_tags:
                    retry=await generate("repair",prompt+"\n直接回答，不解释。",32,q.image)
                    if retry:sub.final=retry.splitlines()[0].strip()
            elif kind=="object":
                raw=await generate("fast","[GUESS]\n"+q.prompt+"\n不进行提问。输出最多5个可能的目标名称，按可能性从高到低，每行一个。",64)
                candidates=[]
                for name in re.split(r"\n|[、,，;；]",raw):
                    name=re.sub(r"^\s*\d+[.、)）]\s*","",name).strip()
                    if name and name not in candidates:candidates.append(name)
                sub.diagnostics["top_candidates"]=candidates[:5]
                fast(candidates[0] if candidates else "")
            else:raise ValueError("Unknown kind")
        except Exception as exc:
            import httpx
            sub.tag(ERROR_TAGS.TIMEOUT if isinstance(exc,(TimeoutError,httpx.TimeoutException)) else ERROR_TAGS.BACKEND_ERROR)
            sub.diagnostics["solver_error"]={"type":type(exc).__name__,"message":str(exc)[:500]}
        if not sub.fast_ms:sub.fast_ms=elapsed()
        if not sub.final_ms:sub.final_ms=elapsed()
        # Only the primary generation contributes primary raw/clean/think flags.
        primary=next((r for r in sub.requests if r["stage"]=="fast" and "raw_empty" in r),None)
        sub.diagnostics["output_flags"]={k:primary[k] if primary else None for k in ("raw_empty","think_overflow","clean_empty")}
        sub.diagnostics["output_flags"]["final_empty"]=not bool(sub.final)
        if not sub.final:sub.tag(ERROR_TAGS.EMPTY_OUTPUT)
        return sub


def norm(s):
    s=unicodedata.normalize("NFKC",s).casefold().strip()
    return "".join(c for i,c in enumerate(s) if c in "-+−" or (c=="." and i+1<len(s) and s[i+1].isdigit()) or not(c.isspace() or unicodedata.category(c).startswith("P")))


def aliases(kind,ref):
    if kind=="object":ref=ref.split("。",1)[0]
    if kind=="cast":
        first,_,rest=ref.partition("\n")
        ref=first.split("（",1)[0]+"/"+rest.partition("：")[2]
    lines=[]
    for line in ref.splitlines():
        lines.extend(re.sub(r"^\s*(?:其他可接受写法|可接受答案|acceptable answers)\s*[:：]\s*","",line,flags=re.I).split("/"))
    return {norm(x) for x in lines if norm(x)}


def grade(card,answer,pool):
    kind,ref=card["kind"],card["reference"].strip()
    if not answer:return "wrong","empty"
    if kind=="code":
        try:ast.parse(answer)
        except SyntaxError:return "wrong","syntax"
        result=pool.verify_code(answer,ref)
        if result["status"]=="done" and result["total"]>0:
            if any("PermissionError" in c["error"] or "ImportError" in c["error"] for c in result["cases"]):
                return "review","restricted_operation"
            return ("correct" if result["passed"]==result["total"] else "wrong"),f'{result["passed"]}/{result["total"]}'
        if result["status"]=="rejected":return "review","restricted_operation"
        return "review",result["status"]
    if kind=="arc":
        try:correct=pp.compact_to_grid(answer)==json.loads(ref)
        except (ValueError,TypeError):return "wrong","matrix_format"
    elif kind=="math":
        m=re.fullmatch(r"直接作答：([^\n]+)\n求助单选：([A-D])",ref)
        if not m:return "review","reference_format"
        if not numeric(answer):return "wrong","number_format"
        try:correct=Decimal(answer)==Decimal(m[1])
        except InvalidOperation:return "review","reference_format"
    elif kind=="poem":
        title,_,body=ref.partition("\n待填部分\n")
        gap,sep,full=body.partition("\n完整原文\n")
        if not sep:return "review","poem_reference"
        if title=="《国风·卫风·木瓜》":
            gap=gap.replace("投我以木李，报之以琼九。","投我以木李，报之以琼玖。")
            full=full.replace("投我以木李，报之以琼九。","投我以木李，报之以琼玖。")
        verse=lambda s:"".join(ch for ch in s if not ch.isspace() and ch not in "，。！？；、：,.!?;:《》“”‘’「」『』\"'")
        a,g,f=map(verse,(answer,gap,full))
        if not g or not f or g not in f:return "review","poem_reference"
        correct=a in (g,f)
    else:
        correct=norm(answer) in aliases(kind,ref)
        if not correct and kind in ("picture","riddle"):return "review","semantic_check"
        if not correct and kind=="cast" and answer not in pp.parse_cast_candidates(card["prompt"]):return "review","unknown_alias"
    return ("correct","match") if correct else ("wrong","mismatch")


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8<<20),b""):h.update(block)
    return h.hexdigest()


def hash_files(paths):
    return hashlib.sha256(json.dumps({p.name:digest(p) for p in sorted(paths)},sort_keys=True).encode()).hexdigest()


def percentile(values,p):
    values=sorted(values)
    return values[math.ceil(p*len(values))-1]


async def cancel_pressure(backend):
    def parse(text,name):
        return sum(float(line.rsplit(" ",1)[1]) for line in text.splitlines() if re.match(r"vllm:"+name+r"(?:\{| )",line))
    async def metrics():
        return (await backend.client.get("/metrics")).text
    results=[]
    for i in range(5):
        before=parse(await metrics(),"generation_tokens_total")
        req=GenerationRequest(f"以第{i+1}个话题写一整篇长文，尽量详细。",max_tokens=256,ignore_eos=True)
        task=asyncio.create_task(backend.generate(req))
        await asyncio.sleep(.08)
        await backend.cancel(req.request_id)
        try:await task
        except (asyncio.CancelledError,Exception):pass
        after=await metrics()
        for _ in range(30):
            if parse(after,"num_requests_running")==0 and parse(after,"generation_tokens_total")>before:break
            await asyncio.sleep(.1)
            after=await metrics()
        delta=parse(after,"generation_tokens_total")-before
        running=parse(after,"num_requests_running")
        next_result=await backend.generate(GenerationRequest("写一句关于青山的话。",max_tokens=16))
        row={"id":req.request_id,"cancelled":req.request_id in backend.cancelled_requests,"generation_token_delta":delta,"running_requests_after":running,"next_ttft_ms":next_result.ttft_ms,"next_elapsed_ms":next_result.elapsed_ms}
        if not row["cancelled"] or not 0<delta<256 or running!=0 or not next_result.text or next_result.elapsed_ms>1000:
            raise RuntimeError(f"Cancellation pressure test failed: {row}")
        results.append(row)
    return results


async def run(args):
    require_dev(args.split)
    questions=public_questions(args.split,args.manifest,args.banks)
    if len(questions)!=448 or len({q.id for q in questions})!=448:
        raise ValueError("Dev must contain 448 unique questions")
    args.out.mkdir(parents=True,exist_ok=True)
    from transformers import AutoTokenizer, AutoProcessor
    import importlib.metadata as metadata
    tokenizer=AutoTokenizer.from_pretrained(args.model,local_files_only=True)
    processor=AutoProcessor.from_pretrained(args.model,local_files_only=True)
    model=Path(args.model)
    files=[p for p in model.iterdir() if p.is_file()]
    run_info={"split":"dev","cast_source_audit":inspect_cast_sources(questions),"max_model_len":args.max_model_len,"model_checkpoint_hash":hash_files(files),
              "tokenizer_hash":hash_files([p for p in files if "tokenizer" in p.name or p.name in ("vocab.json","merges.txt")]),
              "processor_hash":hash_files([p for p in files if "processor" in p.name or "preprocessor" in p.name]),
              "prompt_protocol_version":digest(ROOT/"contracts/prompt_protocol.py"),
              "chat_template_hash":digest(TEMPLATE),"vllm_version":metadata.version("vllm"),
              "dtype":"bfloat16","engine_config_hash":hashlib.sha256(json.dumps(command(args.port,args.model,args.max_model_len)).encode()).hexdigest(),
              "engine_command":command(args.port,args.model,args.max_model_len),"initial_gpu_mib":gpu_mib(),
              "concurrency":args.concurrency,"use_w7c_guards":bool(getattr(args,"use_w7c_guards",False)),"enable_arc_cpu_solver":bool(getattr(args,"enable_arc_cpu_solver",False)),"calib_requests":0,"locked_holdout_requests":0}
    started=time.perf_counter()
    with SandboxPool(4) as pool:
        async with Server(args.port,args.out/"dev_v41_vllm_server.log",args.model,args.max_model_len) as server:
            async with VLLMBackend(args.model,args.port,tokenizer=tokenizer) as backend:
                run_info["startup_s"]=server.startup_s
                run_info["warmup_ms"]=await backend.warmup()
                run_info["cancel_pressure"]=await cancel_pressure(backend)
                run_info["steady_gpu_mib"]=gpu_mib()
                gpu_samples=[run_info["steady_gpu_mib"]]
                async def sample_gpu():
                    while True:
                        gpu_samples.append(await asyncio.to_thread(gpu_mib))
                        await asyncio.sleep(.5)
                sampler=asyncio.create_task(sample_gpu())
                run_info["pre_eval_requests"]=backend.request_count
                solver=Solver(backend,pool,processor,args.max_model_len,use_w7c_guards=bool(getattr(args,"use_w7c_guards",False)),enable_arc_cpu_solver=bool(getattr(args,"enable_arc_cpu_solver",False)))
                submissions=[]
                semaphore=asyncio.Semaphore(args.concurrency)
                async def one(q):
                    async with semaphore:return await solver.solve(q)
                # No reference material is loaded during model requests.
                with (args.out/"dev_v41_pending_submissions.jsonl").open("w",encoding="utf8") as pending:
                    for offset in range(0,len(questions),args.concurrency):
                        batch=await asyncio.gather(*(one(q) for q in questions[offset:offset+args.concurrency]))
                        submissions.extend(batch)
                        for sub in batch:pending.write(json.dumps(asdict(sub),ensure_ascii=False)+"\n")
                        pending.flush()
                        print(f"Dev submitted {len(submissions)}/448",flush=True)
                run_info["dev_model_requests"]=backend.request_count-run_info["pre_eval_requests"]
                sampler.cancel()
                try:await sampler
                except asyncio.CancelledError:pass
                run_info["peak_observed_gpu_mib"]=max(gpu_samples)
                run_info["gpu_sample_count"]=len(gpu_samples)
        run_info["final_gpu_mib"]=gpu_mib()
        run_info["inference_seconds"]=time.perf_counter()-started
        refs=dict(read_dev(args.split,args.manifest,args.banks))
        details=[]
        for sub in submissions:
            card=refs[sub.id]
            fast_grade,fast_reason=grade(card,sub.fast,pool)
            final_grade,final_reason=(fast_grade,fast_reason) if sub.fast==sub.final else grade(card,sub.final,pool)
            if final_grade=="review":sub.tag(ERROR_TAGS.NEEDS_REVIEW)
            if final_grade=="wrong":sub.tag(ERROR_TAGS.WRONG_CHOICE if sub.kind=="cast" else ERROR_TAGS.WRONG_ANSWER)
            if final_reason=="matrix_format":sub.tag(ERROR_TAGS.GRID_SHAPE_ERROR)
            if sub.kind=="code" and final_grade=="wrong":sub.tag(ERROR_TAGS.TEST_FAILURE)
            if fast_grade=="correct" and final_grade!="correct":sub.tag(ERROR_TAGS.VERIFIER_REGRESSION)
            row=asdict(sub)|{"fast_grade":fast_grade,"fast_reason":fast_reason,"final_grade":final_grade,"final_reason":final_reason}
            if sub.kind=="cast" and "cast_full_image_control" in sub.diagnostics:
                control=row["diagnostics"]["cast_full_image_control"]
                control["grade"],control["reason"]=grade(card,control["answer"],pool)
            if sub.kind=="object":
                row["object_top5_correct"]=any(norm(x) in aliases("object",card["reference"]) for x in sub.diagnostics.get("top_candidates",[]))
            details.append(row)
    if len(details)!=448 or len({x["id"] for x in details})!=448:raise ValueError("Incomplete submissions")
    by_kind={}
    for kind in pp.VALID_KINDS:
        rows=[x for x in details if x["kind"]==kind]
        f=sum(x["fast_grade"]=="correct" for x in rows); z=sum(x["final_grade"]=="correct" for x in rows)
        rescued=sum(x["fast_grade"]!="correct" and x["final_grade"]=="correct" for x in rows)
        regressed=sum(x["fast_grade"]=="correct" and x["final_grade"]!="correct" for x in rows)
        by_kind[kind]={"count":len(rows),"fast_correct":f,"final_correct":z,"rescued":rescued,"regressed":regressed,"review":sum(x["final_grade"]=="review" for x in rows),
                       "fast_points":f*WEIGHTS.get(kind,0)/len(rows),"final_points":z*WEIGHTS.get(kind,0)/len(rows),
                       "fast_p50_ms":statistics.median(x["fast_ms"] for x in rows),"fast_p95_ms":percentile([x["fast_ms"] for x in rows],.95),
                       "final_p50_ms":statistics.median(x["final_ms"] for x in rows),"final_p95_ms":percentile([x["final_ms"] for x in rows],.95)}
    fast_score=sum(v["fast_points"] for v in by_kind.values()); final_score=sum(v["final_points"] for v in by_kind.values())
    rows7=[x for x in details if x["kind"]!="object"]
    summary={"unique_ids":sorted(x["id"] for x in details),"total":448,"independent_total":392,"object_total":56,
             "calib_requests":0,"locked_holdout_requests":0,"by_kind":by_kind,"fast_points":fast_score,"final_points":final_score,
             "points_max":160,"harness_weighted_net":final_score-fast_score,
             "rescued":sum(v["rescued"] for k,v in by_kind.items() if k!="object"),"regressed":sum(v["regressed"] for k,v in by_kind.items() if k!="object"),
             "fast_accuracy":sum(x["fast_grade"]=="correct" for x in rows7)/392,
             "final_accuracy":sum(x["final_grade"]=="correct" for x in rows7)/392,
             "object_top5_correct":sum(x.get("object_top5_correct",False) for x in details),
             "fast_p50_ms":statistics.median(x["fast_ms"] for x in details),"fast_p95_ms":percentile([x["fast_ms"] for x in details],.95),
             "final_p50_ms":statistics.median(x["final_ms"] for x in details),"final_p95_ms":percentile([x["final_ms"] for x in details],.95),
             "error_tag_counts":dict(Counter(tag for x in details for tag in x["error_tags"])),
             "changed":sum(x["fast"]!=x["final"] for x in details),"review":sum(x["final_grade"]=="review" for x in details)}
    summary["output_flags"]={k:sum(x["diagnostics"]["output_flags"][k] is True for x in details) for k in ("raw_empty","think_overflow","clean_empty","final_empty")}
    summary["output_flag_primary_count"]=sum(x["diagnostics"]["output_flags"]["raw_empty"] is not None for x in details)
    summary["cast_full_image_control"]={"count":sum("cast_full_image_control" in x["diagnostics"] for x in details),"correct":sum(x["diagnostics"].get("cast_full_image_control",{}).get("grade")=="correct" for x in details)}
    summary["output_flags_all_generations"]={k:sum(r.get(k) is True for x in details for r in x["requests"]) for k in ("raw_empty","think_overflow","clean_empty")}
    summary["generation_requests_with_output_flags"]=sum("raw_empty" in r for x in details for r in x["requests"])
    summary["http_400_count"]=(args.out/"dev_v41_vllm_server.log").read_text(errors="replace").count("400 Bad Request")
    arc=next(x for x in details if x["id"]=="bank-49-01")
    summary["arc_bank_49_01"]={"requests":[{k:r.get(k) for k in ("stage","prompt_tokens","max_tokens","error")} for r in arc["requests"]],"fast_grade":arc["fast_grade"],"final_grade":arc["final_grade"]}
    summary["code_fast_ast_valid"]=sum(not x["diagnostics"].get("fast_ast_error","missing") for x in details if x["kind"]=="code")
    summary["harness_net"]=summary["rescued"]-summary["regressed"]
    run_info["total_seconds"]=time.perf_counter()-started
    errors=[x for x in details if x["final_grade"]!="correct" or x["fast_grade"]!="correct" or x["fast"]!=x["final"] or x["error_tags"]]
    for name,obj in [("run",run_info),("summary",summary),("errors",errors)]:
        (args.out/f"dev_v41_{name}.json").write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    (args.out/"dev_v41_details.jsonl").write_text("".join(json.dumps(x,ensure_ascii=False)+"\n" for x in details),encoding="utf8")
    print(json.dumps({k:v for k,v in summary.items() if k!="unique_ids"},ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--split",default="dev")
    parser.add_argument("--manifest",type=Path,default=ROOT/"contracts/split_manifest.json")
    parser.add_argument("--banks",type=Path,default=ROOT/"benchmark/banks")
    parser.add_argument("--out",type=Path,default=ROOT/"error_logs")
    parser.add_argument("--model",default=MODEL)
    parser.add_argument("--port",type=int,default=18084)
    parser.add_argument("--concurrency",type=int,default=4)
    parser.add_argument("--max-model-len",type=int,default=8192)
    parser.add_argument("--use-w7c-guards",action="store_true",default=False)
    parser.add_argument("--enable-arc-cpu-solver",action="store_true",default=False)
    args=parser.parse_args()
    require_dev(args.split)
    if args.concurrency<1:raise ValueError("concurrency must be positive")
    asyncio.run(run(args))


if __name__=="__main__":
    main()
