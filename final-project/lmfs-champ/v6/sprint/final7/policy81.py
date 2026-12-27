"""Combine the evidence policies with an optional finite-relation ARC solver."""
from policy80 import create
from make_runner import D,build,replace
def make():
    f=create()
    f['harness/arc_consistency.py']=(D/'arc_consistency.py').read_bytes()
    replace(f,'launch.py','"V78_", "V80_"','"V78_", "V80_", "V81_"')
    replace(f,'launch.py',"extras={'V80_ORDER'", "extras={'V81_RELATION','V80_ORDER'")
    replace(f,'harness/arc_search.py','''                if os.getenv("V74_OBJECTS")=="1":''','''                if os.getenv("V81_RELATION")=="1":
                    from harness.arc_consistency import solve_arc_cpu as solver
                elif os.getenv("V74_OBJECTS")=="1":''')
    return f
if __name__=='__main__':build('relations81',make())
