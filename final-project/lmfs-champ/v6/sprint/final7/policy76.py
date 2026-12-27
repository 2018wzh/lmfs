"""Isolated controls for instructor roles and selective dual-order revision."""
from policy74 import runtime
from make_runner import D,replace,build
def build76():
    files=runtime()
    files['harness/review_roles.py']=(D/'review_roles.py').read_bytes()
    replace(files,'launch.py','"V73_", "V74_"','"V73_", "V74_", "V75_", "V76_"')
    replace(files,'launch.py',"extras={'V74_NUMERIC'", "extras={'V76_REVIEW','V76_CASES','V76_PICTURE','V76_RIDDLE','V76_POEM','V6_CAST_DEBIAS','V74_NUMERIC'")
    for file in ('code_codet','verse_recall'):
        path='harness/'+file+'.py'
        files[path]=files[path].replace(b'\r\n',b'\n')
    replace(files,'harness/code_codet.py','    raw_outputs = list(await generate_many_fn(gen_specs)) if time.monotonic() < deadline else []',
        '''    if high_temp_k6 and (os.getenv("V76_REVIEW")=="1" or os.getenv("V76_CASES")=="1"):
        from harness.review_roles import code_roles
        gen_specs=code_roles(gen_specs,base_code_prompt,incumbent,func_name)
    raw_outputs = list(await generate_many_fn(gen_specs)) if time.monotonic() < deadline else []''')
    p='harness/solvers.py'
    replace(files,p,'        decision = "same" if alt == best.answer else "invalid"', '''        if os.getenv("V76_PICTURE")=="1" and not _picture_initial(session.state):
            from harness.review_roles import alternative
            alt=await alternative(session,best,alt,self._prompt(session),"picture")
        decision = "same" if alt == best.answer else "invalid"''')
    replace(files,p,'        conflict = bool(alt) and alt.casefold() != first.casefold() and not session.is_excluded(alt)', '''        if os.getenv("V76_RIDDLE")=="1":
            from harness.review_roles import alternative
            alt=await alternative(session,best,alt,prompt,"riddle")
        conflict = bool(alt) and alt.casefold() != first.casefold() and not session.is_excluded(alt)''')
    replace(files,'harness/verse_recall.py','        title_job=asyncio.create_task(title_lane(session,prompt,add,trace,ambiguous=ambiguous["title"]))',
    '''        async def query_title():
            if os.getenv("V76_POEM")=="1" and alt:
                from harness.review_roles import tail_lane
                if await tail_lane(session,prompt,add,trace,ambiguous):return
            await title_lane(session,prompt,add,trace,ambiguous=ambiguous["title"])
        title_job=asyncio.create_task(query_title())''')
    return files
if __name__=='__main__':build('roles76',build76())
