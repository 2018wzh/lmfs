from pathlib import Path
p=Path('evals/w21/run.sh')
s=p.read_text().replace('evals/w21','evals/w41').replace('test "$gpu" = 1','test "$gpu" = 1 || test "$gpu" = 0').replace('nvidia-smi -i 1','nvidia-smi -i $gpu').replace('1979$gpu','1809$gpu').replace('--model "$R/base_mb"','--model "${BASE:-$R/base_mb}"')
s=s.replace('source "$R/reports/w2_v8.env"',r'''source "$R/reports/w2_v8.env"
if [[ ${V9_RIDDLE_COT:-0} == 1 ]]; then
python3 - <<'PY'
from pathlib import Path
p=Path('harness/solvers.py')
s=p.read_text()
a=s.index('        res = await session.call_generate',s.index('    async def _answer(session: QuestionSession'))
b=s.index('    async def _generate(',a)
s=s[:a]+"""        import re
        prompt=prompt.split('\\n只输出最简答案。')[0]+'\\n用<clue>写18字以内的解题线索</clue>，换行只写答案。'
        res=await session.call_generate(GenerationRequest(prompt,max_tokens=32))
        if res is None:return None
        raw=(res.text or '').strip()
        m=re.fullmatch(r'<clue>[^<>\\n]{1,18}</clue>\\n([^\\n]+)',raw)
        return m[1].strip() if m else ''

"""+s[b:]
p.write_text(s)
PY
fi''')
Path('gate.sh').write_text(s)
