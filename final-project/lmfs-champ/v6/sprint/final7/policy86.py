"""Compare free-form prompts, an explicitly schema-constrained request with skip, and student-decided reminders."""
from policy85 import recipe
from make_runner import D,build,replace
def create():
    f=recipe()
    replace(f,'launch.py','"V82_"','"V82_", "V86_"')
    replace(f,'launch.py',"'V82_ON'","'V86_STRUCT','V86_ASK','V86_PATIENT','V86_MATH','V82_ON'")
    p='harness/native_gate.py'
    replace(f,p,"    policy='pick' if os.getenv('V82_PICK')=='1'else 'free'","""    policy='pick' if os.getenv('V82_PICK')=='1'else 'free'
    if os.getenv('V86_STRUCT')=='1':policy='schema'
    elif os.getenv('V86_ASK')=='1':policy='request'""")
    replace(f,p,"    if kind=='riddle':upper=min(upper,144)","""    if os.getenv('V86_PATIENT')=='1':
        # Longer only when actual time remains. The existing question clock still owns cancellation.
        seconds=min(remaining,4.25 if kind=='math' else 3.4)
        upper=448 if kind=='math'else 320
    if kind=='riddle':upper=min(upper,144)""")
    replace(f,p,"    if not active()or(kind=='riddle'","    if os.getenv('V86_MATH')=='1':return alternate\n    if not active()or(kind=='riddle'")
    p='harness/native_turn.py'
    replace(f,p,"            if policy not in ('free','pick','optional'):","            if policy not in ('free','pick','optional','schema','request'):")
    replace(f,p,"        prompt=native_user(tok,task_prompt(q,kind,view),bool(image))","""        instructions=task_prompt(q,kind,view)
        if policy in ('schema','request')and view:
            instructions+='\\nYour first line should be a single <zoom> request with one capital letter, immediately followed by the closing tag. Choose a location with small labels or distinguishing features. X means no new image. Then check the result briefly before the final short answer.'
        prompt=native_user(tok,instructions,bool(image))""")
    replace(f,p,"""            if policy=='free':
                first=prompt
                req=GenerationRequest(first,image=image,max_tokens=cap,stop=('</zoom>',),native=True)""","""            if policy in ('free','request','schema'):
                first=prompt
                req=GenerationRequest(first,image=image,max_tokens=12,regex='<zoom>[A-IX]</zoom>',native=True)if policy=='schema'else GenerationRequest(first,image=image,max_tokens=cap,stop=('</zoom>',),native=True)""")
    replace(f,p,"            if policy=='free':\n                if '<zoom>'not in emitted:","            if policy in ('free','request','schema'):\n                if '<zoom>'not in emitted:")
    replace(f,p,"                if not m or result.finish_reason!='stop' or CLOSE in result.token_ids:return finish('invalid_action')","""                if not m or result.finish_reason!='stop' or CLOSE in result.token_ids:return finish('invalid_action')""")
    return f
if __name__=='__main__':build('native86',create())
