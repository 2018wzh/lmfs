"""Verify the deliverables on disk. Use an offline browser without a local server."""
from pathlib import Path
from playwright.sync_api import sync_playwright
import csv,os,sys,tempfile,json,hashlib
from index_cases import ROOT,D,read
from publish import export,annotate

def check(root, store=None):
    files=['V7_SWARM_REVIEW.html','V7_SWARM_REVIEW.csv']
    with tempfile.TemporaryDirectory()as tmp:
        export(annotate(),Path(tmp))
        for f in files:assert (Path(tmp)/f).read_bytes()==(root/f).read_bytes()
    rows=list(csv.DictReader((root/files[1]).open(encoding='utf-8-sig')))
    assert len(rows)==len({r['匿名题号']for r in rows})==448
    assert sum(r['范围']=='七科' and r['同轮漏选']=='是'for r in rows)==22
    assert all(not any(x.startswith(('=','+','-','@'))for x in r.values())for r in rows)
    entry=root/files[0]
    errors=[];external=[]
    with sync_playwright()as pw:
        shells=sorted((Path(os.environ.get('LOCALAPPDATA','.'))/'ms-playwright').glob('chromium_headless_shell-*/*/chrome-headless-shell.exe'))
        browser=pw.chromium.launch(headless=True,executable_path=str(shells[-1])if shells else None)
        page=browser.new_page(offline=True,locale='zh-CN',viewport={'width':1390,'height':970})
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.on('request',lambda r:external.append(r.url)if not r.url.startswith('file:')else None)
        page.goto(entry.as_uri(),wait_until='load')
        loc=page.locator
        assert not errors,errors
        assert loc('#count').inner_text()=='141 题'
        if store:page.screenshot(path=str(store/'desktop.png'))
        for op,n in dict(loss=141,all=392,miss=87,review=50,ok=251,swing=4,spare=22,nativelost=6,cost=4,native=92,never=119,game=42).items():
            loc('#mode').select_option(op)
            assert loc('#count').inner_text()==f'{n} 题',(op,loc('#count').inner_text())
        loc('#cause').select_option(index=1);assert 0<int(loc('#count').inner_text().split()[0])<42
        loc('#reset').click()
        loc('#next').click()
        assert loc('#page').inner_text().startswith('2 /')
        loc('#prev').click()
        old=loc('#article .mono').first.inner_text()
        loc('#forward').click()
        assert loc('#article .mono').first.inner_text()!=old
        loc('#back').click()
        assert loc('#article .mono').first.inner_text()==old
        loc('#query').fill('88c630c6ec87')
        assert '原生' in loc('#article').inner_text() and '程序' in loc('#article').inner_text()
        loc('#article summary').first.click()
        assert 'math_fast'in loc('#article').inner_text()
        loc('#query').fill('zzzzz')
        assert loc('.empty').is_visible()
        loc('#reset').click()
        page.goto(entry.as_uri()+'#b05ba91dfc48')
        assert '第三解' in loc('#article h2').inner_text()
        loc('#reset').click()
        for w in [320,390,640,735,935,1280,1480]:
            page.set_viewport_size({'width':w,'height':970})
            for k in ['main','cast','code','math','arc','picture','poem','riddle','object']:
                loc(f'#kinds [data-k="{k}"]').click()
                assert loc('#article h2').count()==1
                if k=='object':assert loc('#count').inner_text()=='56 题'
                page.evaluate("document.querySelectorAll('#article details').forEach(d=>d.open=true)")
                assert page.evaluate("document.documentElement.scrollWidth<=innerWidth"),(k,w)
                if store and w==390 and k=='math':page.screenshot(path=str(store/'mobile.png'),full_page=True)
        # Draw each pair on a narrow display including the score-only and missing-reply rows.
        page.set_viewport_size({'width':350,'height':953})
        result=page.evaluate("""() => {
          const bad=[];
          for(const c of cases){
             detail(c,1);const a=document.getElementById('article');
             if(!a.textContent.includes(c.id)||a.querySelectorAll('.run').length!==2||!a.textContent.includes(c.diagnosis))bad.push(c.id)
             if(document.documentElement.scrollWidth>innerWidth)bad.push(c.id+' width');
          }
          return bad
        }""")
        assert not result,result
        browser.close()
        assert not errors and not external,(errors,external)
        print('448/448 pairs verified, 7 display widths. No browser errors or external requests.')
if __name__=='__main__':
    assert __debug__
    check(ROOT,Path(sys.argv[1]) if len(sys.argv)>1 else None)
