"""Build the single-batch control with identical event schema and guarded entrypoint."""
from make_runner import D,build,source,instrument,replace
def control():
    f=instrument(source())
    replace(f,'launch.py','"V7_", "V71_"','"V7_", "V71_", "V72_", "V73_", "V74_"')
    replace(f,'launch.py',"extras={'V71_FLEX'", "extras={'V72_FIXED','V72_ORIGINAL','V71_FLEX'")
    replace(f,'harness/solvers.py','                results = await session.call_generate_many(reqs, timeout_s=budget_s)', '''                for i,req in enumerate(reqs):
                    audit.emit("calc_link",slot=i,request=req.request_id,view="full",limit=req.max_tokens,
                               temperature=req.temperature,prompt_sha=audit.digest(req.prompt))
                audit.emit("branch_plan",fixed=True,original=True,view="parallel",reason="full_batch",skipped=[])
                results = await session.call_generate_many(reqs, timeout_s=budget_s)''')
    return f
if __name__=='__main__':build('anchor73',control())
