"""Production student-native thinking and model-initiated visual continuation."""
from native_policy83 import active
from make_runner import build,D,replace
def runtime():
    f=active()
    f['harness/native_gate.py']=(D/'native_gate.py').read_bytes()
    replace(f,'launch.py',"'V82_FUSED'", "'V82_PICK','V82_WIDE'")
    p='harness/solvers.py'
    replace(f,p,'from harness import flexible, exact_check','from harness import flexible, exact_check, native_gate')
    replace(f,p,"if stage==\"alternate\" and img and os.getenv('V71_IMAGES')=='1':","if stage==\"alternate\" and img and os.getenv('V71_IMAGES')=='1' and os.getenv('V82_VIEW')!='1':")
    replace(f,p,'        decision = "same" if alt == best.answer else "invalid"', '''        if native_gate.active()and not _picture_initial(session.state):
            alt=await native_gate.revise(session,"picture",best,alt)
        decision = "same" if alt == best.answer else "invalid"''')
    replace(f,p,'        conflict = bool(alt) and alt.casefold() != first.casefold() and not session.is_excluded(alt)', '''        if native_gate.active():
            alt=await native_gate.revise(session,"riddle",best,alt)
        conflict = bool(alt) and alt.casefold() != first.casefold() and not session.is_excluded(alt)''')
    replace(f,p,'            chosen = str(res.get("chosen") or "")','''            if native_gate.active():
                res=await native_gate.math(session,res,fast_val)
                if not session.is_current(generation) or session.opponent_active:return None
            chosen = str(res.get("chosen") or "")''')
    # Native view and the old program-focused view are independent controls in the experiments.
    replace(f,'harness/trace_log.py','seed=getattr(req,"seed",None),prompt_sha=', 'student_native=bool(getattr(req,"native",False)),seed=getattr(req,"seed",None),prompt_sha=')
    return f
if __name__=='__main__':build('v7native84',runtime())
