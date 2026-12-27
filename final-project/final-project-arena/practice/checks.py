"""Check function submissions in short-lived Python processes. Not a security sandbox."""
import asyncio
import json
import os
import sys
import tempfile

TIMEOUT = 5

SLOTS = asyncio.Semaphore(3)
WORKER = r"""
import ast, builtins, contextlib, io, json, sys
if sys.platform.startswith("linux"):
    import resource
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

# Preload common modules before restricting file and network operations.
modules = {name: __import__(name) for name in (
    "math cmath collections itertools functools operator heapq re bisect string "
    "statistics fractions decimal typing random array copy datetime numbers"
).split()}

def load_module(name, globals=None, locals=None, fromlist=(), level=0):
    if level or name not in modules or any(n.startswith("_") or n=="*" for n in fromlist or ()):
        raise ImportError("仅支持常用标准库和显式导入，请人工核验")
    return modules[name]

def guard(event, args):
    if event == "open" or event.startswith(("os.", "socket.", "subprocess.", "ctypes.", "shutil.", "winreg.", "sys.")):
        raise PermissionError("测试只支持计算，不允许文件、进程或网络操作")

class Capture(io.StringIO):
    def write(self, text):
        super().write(text[:max(0, 800-self.tell())])
        return len(text)

safe = {k:v for k,v in vars(builtins).items() if k not in {
    "open","eval","exec","compile","input","breakpoint","globals","locals",
    "vars","getattr","setattr","delattr","help","exit","quit","__loader__","__spec__"
}}
safe["__import__"] = load_module
sys.addaudithook(guard)
source,tests=json.load(sys.stdin)
rows=[]
for line in tests:
    capture=Capture()
    item=dict(test=line,passed=False,actual="",expected="",error="")
    with contextlib.redirect_stdout(capture),contextlib.redirect_stderr(capture):
        try:
            expr=ast.parse(line).body[0].test
            assert len(expr.ops)==1 and isinstance(expr.ops[0],ast.Eq)
            tree=ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node,ast.Attribute) and node.attr.startswith("_") and node.attr!="__add__":
                    raise PermissionError("私有属性访问需人工核验")
            env={"__name__":"submission","__builtins__":safe.copy()}
            exec(compile(tree,"submission.py","exec"),env)
            expected=eval(compile(ast.Expression(expr.comparators[0]),"test","eval"),env)
            item["expected"]=repr(expected)[:500]
            actual=eval(compile(ast.Expression(expr.left),"test","eval"),env)
            item["actual"]=repr(actual)[:500]
            assert actual==expected
            item["passed"]=True
        except BaseException as exc:
            item["error"]=type(exc).__name__+" "+str(exc)[:300]
    item["stdout"]=capture.getvalue()[:800]
    rows.append(item)
print(json.dumps(rows,ensure_ascii=True))
"""


async def run(source, reference):
    tests=[s.strip() for s in reference.splitlines() if s.startswith("assert ")]
    if not tests:
        return {"status":"未找到测试断言"}
    if source.strip().startswith("```") and source.strip().endswith("```"):
        source="\n".join(source.strip().splitlines()[1:-1])
    async with SLOTS:
        try:
            with tempfile.TemporaryDirectory(prefix="lmfs-check-") as work:
                return await _execute(source, tests, work)
        except TimeoutError:
            return {"status":"执行超时，已停止 Python 子进程，请人工核验"}
        except (OSError, NotImplementedError):
            return {"status":"Python 子进程无法启动或运行，未完成测试，请人工核验"}
        except (ValueError, RecursionError):
            return {"status":"输出过多或格式无效，请人工核验"}


async def _execute(source, tests, work):
    env = {k:os.environ[k] for k in ("SystemRoot","WINDIR") if k in os.environ}
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-S", "-B", "-X", "utf8", "-c", WORKER,
        cwd=work, env=env, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        async with asyncio.timeout(TIMEOUT):
            proc.stdin.write(json.dumps([source,tests]).encode())
            proc.stdin.close()
            data=bytearray()
            while chunk:=await proc.stdout.read(4096):
                data.extend(chunk)
                if len(data)>65536:
                    raise ValueError()
            if await proc.wait():
                return {"status":"Python 运行异常或资源超限，请人工核验"}
        rows=json.loads(data)
        if not isinstance(rows,list) or len(rows)!=len(tests):
            raise ValueError()
        for row,line in zip(rows,tests):
            if not isinstance(row,dict) or row.get("test")!=line or type(row.get("passed"))!=bool:
                raise ValueError()
            if not all(isinstance(row.get(k),str) for k in ("actual","expected","stdout","error")):
                raise ValueError()
        return {"status":"done","cases":rows}
    finally:
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
