"""Local acceptance checks using Chromium in offline mode. No web server."""
import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright

def main(argv=None):
    ap=argparse.ArgumentParser()
    ap.add_argument('page',type=Path)
    ap.add_argument('--compact',type=Path)
    ap.add_argument('--json',type=Path)
    args=ap.parse_args(argv)
    with sync_playwright() as play:
        browser=play.chromium.launch(headless=True)
        p=browser.new_page(viewport={'width':1370,'height':1040},offline=True)
        p.set_default_timeout(5500)
        failures=[]
        p.on('pageerror',lambda e: failures.append(str(e)))
        p.on('request',lambda r: failures.append(r.url[:80]) if not r.url.startswith('file:') else None)
        p.on('console',lambda m: failures.append(m.text[:120]) if m.type=='error' else None)
        p.goto(args.page.resolve().as_uri())
        def check(sel,term):
            value=p.locator(sel).inner_text()
            assert term in value, (sel,term,value[:150])
        assert p.locator('#trace option').count()==5
        check('#timing','228.031')
        check('#timing','3.152')
        check('#explain','+6.433')
        check('#systemMetrics','299.484')
        p.click('#helpOpen')
        assert p.is_visible('dialog')
        p.click('#helpClose')
        p.select_option('#layer','36')
        check('#layerDetails','36')
        p.click('[data-layer="11"]')
        assert p.input_value('#layer')=='11'
        p.select_option('#side','1')
        check('#stepDetails','65.59')
        p.click('#full')
        check('#timing','201')
        p.select_option('#replica','1')
        check('#timing','203')
        p.select_option('#replica','0')
        p.click('#local')
        p.click('#in')
        check('#rangeLabel','9.0')
        p.locator('#pan').press('ArrowRight')
        p.click('#out')
        p.click('#center')
        p.click('.bar.kv')
        check('#inspect','传输')
        p.click('[data-example="wait"]')
        check('#lifecycle','58.511')
        p.click('#firstStep')
        check('#timelineHeading','137')
        p.click('[data-example="long"]')
        check('#itldetails','10.761')
        p.click('#tokenStep')
        check('#timelineHeading','81')
        check('#timing','7.365')
        p.click('#request')
        p.select_option('#token','64')
        check('#itldetails','345.010')
        p.click('#waitMost')
        check('#requestHeading','126')
        p.click('#pauseMost')
        check('#itldetails','10.761')
        for i in range(5):
            p.select_option('#trace',str(i))
            for w in ('0','1'):
                p.select_option('#replica',w)
                p.click('[data-example="queue"]')
                p.click('#full')
                p.click('#request')
                p.select_option('#rid','127')
                check('#requestHeading','127')
                p.click('#tokenStep')
                assert not p.is_visible('#error')
        p.select_option('#trace','0')
        for width in (320,375,640,800,1320):
            p.set_viewport_size({'width':width,'height':930})
            p.wait_for_timeout(140)
            for page in ('full','local','request'):
                p.click('#'+page)
                assert p.evaluate('document.documentElement.scrollWidth <= innerWidth+1'),(page,width)
        if args.compact:
            p.set_input_files('#file',args.compact)
            p.locator('#source').filter(has_text='导入').wait_for()
            assert not p.is_visible('#layerPanel')
            p.click('[data-example="long"]')
            check('#itldetails','10.761')
            p.click('#restore')
        if args.json:
            p.set_input_files('#file',args.json)
            p.locator('#source').filter(has_text='导入').wait_for()
            assert p.is_visible('#layerPanel')
            p.click('#restore')
        p.set_input_files('#file',{'name':'invalid.json','mimeType':'application/json','buffer':b'{"schema":"none"}'})
        p.wait_for_selector('#error')
        assert not failures,failures
        browser.close()
        print('PASS 5 traces, both replicas, 3 views, 5 viewport widths, drill-down and import. No HTTP requests or JS errors.')

if __name__=='__main__':
    main()
