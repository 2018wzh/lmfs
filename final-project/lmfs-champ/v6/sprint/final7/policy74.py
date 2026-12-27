"""Keep the two evidence validators, image reader and length floor independently switchable."""
from anchor import control
from make_runner import D,build,replace
def runtime():
    f=control()
    for module in ('quantities','arc_objects'):f['harness/'+module+'.py']=(D/(module+'.py')).read_bytes()
    replace(f,'launch.py',"extras={'V72_FIXED'", "extras={'V74_NUMERIC','V74_OBJECTS','V74_MINIMUM','V74_READER','V72_FIXED'")
    p='harness/solvers.py'
    f[p]=f[p].replace(b'\r\n',b'\n')
    replace(f,p,'            cache={}\n\n            async def _gen_many','            cache={};script_text=[]\n\n            async def _gen_many')
    replace(f,p,'                    return await flexible.math_paths(session,reqs,specs,fast_val,deadline,_eval_calc)',
        '''                    values=await flexible.math_paths(session,reqs,specs,fast_val,deadline,_eval_calc)
                    script_text.extend(values)
                    return values''')
    replace(f,p,'''                results = await session.call_generate_many(reqs, timeout_s=budget_s)
                return [r.text if r is not None else None for r in results]''',
    '''                results = await session.call_generate_many(reqs, timeout_s=budget_s)
                script_text.extend(r.text if r is not None else None for r in results)
                return list(script_text)''')
    replace(f,p,'            if os.getenv("V7_MATH_FACTS") == "1":','''            if os.getenv("V74_NUMERIC")=="1":
                from harness import quantities
                res=quantities.propose(session,res,script_text)
            if os.getenv("V7_MATH_FACTS") == "1":''')
    p='harness/arc_search.py'
    replace(f,p,'''                from harness.arc_relations import solve_arc_cpu as solver''','''                if os.getenv("V74_OBJECTS")=="1":
                    from harness.arc_objects import solve_arc_cpu as solver
                else:
                    from harness.arc_relations import solve_arc_cpu as solver''')
    p='harness/flexible.py'
    replace(f,p,'    eligible=bool(image and seconds>=1.1)', '''    if not fixed and os.getenv("V74_MINIMUM")=="1":
        # A cap only, never an extension of the request deadline.
        limits=[max(128,x) for x in limits]
    eligible=bool(image and seconds>=1.1)''')
    p='harness/fact_calc.py'
    replace(f,p,'    return GenerationRequest(prompt, image=image, max_tokens=task.limit(second), temperature=0.0)', '''    if os.getenv("V74_READER")=="1" and task.kind!="angle" and not second:
        detail="Use 1 for blue and 0 for white." if task.kind=="percent" else "Each printed number is one cell. Ignore shading."
        prompt="[CHECK]\\nTranscribe the entire grid as a nested JSON array of integers, one array per row from top to bottom, cells left to right. "+detail+" Output only the array."
    return GenerationRequest(prompt, image=image, max_tokens=task.limit(second), temperature=0.0)''')
    replace(f,p,'    rows = json.loads(response.text)','''    text=response.text
    if os.getenv("V74_READER")=="1":
        # Remove an exact enclosing Markdown code block only. No arbitrary payload recovery.
        match=re.fullmatch(r"\\s*\\x60{3}(?:json)?[ \\t]*\\r?\\n(.+?)\\r?\\n\\x60{3}\\s*",text,re.S|re.I)
        if match:text=match[1]
    rows = json.loads(text)''')
    return f
if __name__=='__main__':build('proof74',runtime())
