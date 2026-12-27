"""New policies are opt-in and preserve original computed clusters and submit margins."""
from policy78 import make
from make_runner import D,replace,build
def create():
    f=make()
    f['harness/tie_review.py']=(D/'tie_review.py').read_bytes()
    replace(f,'launch.py','"V77_", "V78_"','"V77_", "V78_", "V80_"')
    replace(f,'launch.py',"extras={'V78_EVIDENCE'", "extras={'V80_ORDER','V80_RECALC','V80_BOTH','V78_EVIDENCE'")
    replace(f,'harness/solvers.py','''            if not res.get("facts_verified") and os.getenv("V6_NUMERIC_VOTE") == "1":''',
    '''            if any(os.getenv(k)=="1"for k in ("V80_ORDER","V80_RECALC","V80_BOTH")) and session.is_current(generation):
                from harness.tie_review import review
                mode="both" if os.getenv("V80_BOTH")=="1" else "vote" if os.getenv("V80_ORDER")=="1" else "recalc"
                res=await review(session,res,fast_val,deadline,_eval_calc,script_text,mode)
            if not res.get("facts_verified") and os.getenv("V6_NUMERIC_VOTE") == "1":''')
    return f
if __name__=='__main__':build('resolve80',create())
