"""Independently test the numeric evidence extension after fixing the observation definition."""
from policy77 import latest
from make_runner import D,build,replace
def make():
    f=latest()
    f['harness/numeric_evidence.py']=(D/'numeric_evidence.py').read_bytes()
    replace(f,'launch.py','"V75_", "V76_"','"V75_", "V76_", "V77_", "V78_"')
    replace(f,'launch.py',"extras={'V76_CAST_DETAIL'", "extras={'V78_EVIDENCE','V76_CAST_DETAIL'")
    p='harness/solvers.py'
    replace(f,p,'            if os.getenv("V7_MATH_FACTS") == "1":','''            if os.getenv("V78_EVIDENCE")=="1":
                from harness import numeric_evidence
                res=numeric_evidence.propose(session,res,script_text)
            if os.getenv("V7_MATH_FACTS") == "1":''')
    return f
if __name__=='__main__':build('evidence78',make())
