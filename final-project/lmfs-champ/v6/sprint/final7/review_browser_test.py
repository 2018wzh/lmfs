"""Check the local report without exposing its contents or reaching a web service."""
import sys,os,json
from playwright.sync_api import sync_playwright
from pathlib import Path
D=Path(__file__).resolve().parent
def run(name):
    problems=[];attempts=[]
    with sync_playwright() as p:
        shells=sorted((Path(os.environ.get('LOCALAPPDATA','.'))/'ms-playwright').glob('chromium_headless_shell-*/*/chrome-headless-shell.exe'))
        browser=p.chromium.launch(headless=True,executable_path=str(shells[-1])if shells else None)
        page=browser.new_page(viewport={'width':1340,'height':980},offline=True,locale='zh-CN')
        page.on('pageerror',lambda e:problems.append(str(e)))
        page.on('request',lambda r:attempts.append(r.url) if not r.url.startswith('file:')else None)
        page.goto((D/name).as_uri(),wait_until='load')
        page.wait_for_selector('#subjects button',timeout=9000)
        assert page.locator('#subjects button').count()==7
        page.locator('#mode').select_option('all')
        assert page.locator('#items button').count()==10
        first=page.locator('#items button .mono').first.inner_text()
        page.locator('#items button').nth(1).click()
        assert first not in page.locator('#question').inner_text()
        page.locator('#query').fill(first)
        assert page.locator('#items button').count()==1 and first in page.locator('#question').inner_text()
        page.locator('#query').fill('')
        page.locator('#next').click();assert page.locator('#page').inner_text().startswith('2')
        page.locator('#back').click();assert page.locator('#page').inner_text().startswith('1')
        page.locator('#mode').select_option('diff')
        print(name,page.locator('#score').inner_text(),page.locator('#scope').inner_text(),page.locator('#version option').count())
        if page.locator('#version option[value="z7nsview"]').count():
            page.locator('#version').select_option('z7nsview')
            page.locator('#info').filter(has_text='z7nsview_a').wait_for()
            page.locator('#mode').select_option('zoom')
            assert '23' in page.locator('#count').inner_text()
            assert '双图续推完成' in page.locator('#events').inner_text()
            assert '原图 + 局部' in page.locator('#calls').inner_text()
        page.evaluate('window.scrollTo(0,0)')
        page.screenshot(path=str(D/'desktop_check.png'))
        for width in [320,430,768,850,1024,1440]:
            page.set_viewport_size({'width':width,'height':910})
            for i in range(7):
                page.locator('#subjects button').nth(i).click()
                assert page.locator('#items button').count()==10
                assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth'),width
                if width==430 and i==2:page.screenshot(path=str(D/'mobile_check.png'),full_page=True)
        page.locator('#version').select_option('base')
        page.locator('#delta').filter(has_text='+0.00').wait_for()
        page.locator('#run').select_option('mb_tuning')
        page.locator('#score').filter(has_text='101.96').wait_for()
        page.locator('#mode').select_option('lost')
        assert page.locator('#detail').is_hidden()
        page.locator('#version').select_option('vh71')
        page.locator('#info').filter(has_text='vh71_a').wait_for()
        assert not page.locator('#fail').inner_text()
        print('external requests',len(attempts),'page errors',len(problems))
        assert not problems and not attempts
        browser.close()
if __name__=='__main__':run(sys.argv[1])
