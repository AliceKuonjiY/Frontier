"""Exercise the self-contained 25 QPS comparison in offline Chromium."""
import argparse
from base64 import b64decode
import gzip
import json
from pathlib import Path
from statistics import median

from playwright.sync_api import expect, sync_playwright


def reference(path):
    """Compute expected values from the embedded records, outside the viewer."""
    src = path.read_bytes()
    assert b'<div id="app" hidden>' in src
    values = {}
    for seed in (46, 42, 43, 44, 45):
        data = src.split(f'<script id="s{seed}" type="application/octet-stream">'.encode(), 1)[1]
        packet = json.loads(gzip.decompress(b64decode(data.split(b"</script>", 1)[0])))
        assert packet["seed"] == seed
        left, right = packet["runs"]
        assert [len(r["dec"]) for r in (left, right)] == [2, 3]
        assert [q["arrival_ms"] for q in left["req"]] == [q["arrival_ms"] for q in right["req"]]
        values[seed] = [r["metrics"] for r in (left, right)]
    return values


def check_metrics(page, rows):
    table = page.locator("#summary tbody tr")
    expect(table).to_have_count(2)
    for i, expected in enumerate(rows):
        cells = table.nth(i).locator("td").all_inner_texts()
        assert cells[0] == ("25 / 4.4", "25 / 4.5")[i]
        assert cells[1] == ("P4/A4/F8", "P2/A6/F8")[i]
        for k, key in enumerate(("c_mean", "tps", "tps_user", "ttft_ms", "tpot_ms", "e2e_ms"), 2):
            displayed = cells[k].strip().replace(",", "")
            tolerance = .500001 * 10**-len(displayed.partition(".")[2])
            assert abs(float(displayed) - expected[key]) <= tolerance, (key, expected[key], displayed)


def check_paint(page, selector):
    canvas = page.locator(selector)
    expect(canvas).to_be_visible()
    assert canvas.evaluate("""c => {
        const data = c.getContext('2d').getImageData(0,0,c.width,c.height).data;
        for (let i=0;i<data.length;i+=4) {
            if (data[i+3] && Math.abs(data[i]-data[i+2])>45) return true;
        }
        return false;
    }"""), selector


def exercise(page, values):
    expect(page.locator("#app")).to_be_visible(timeout=20000)
    expect(page.locator("#seed")).to_have_value("46")
    expect(page.locator("#seed option")).to_have_count(5)
    page.click("#help")
    expect(page.locator("#guide")).to_be_visible()
    page.click("#close")
    for seed, metrics in values.items():
        page.select_option("#seed", str(seed))
        expect(page.locator("#status")).to_be_hidden(timeout=20000)
        page.click("#round")
        check_metrics(page, metrics)
        expect(page.locator("#rid")).to_have_attribute("max", str(metrics[0]["trace_size"] - 1))
        page.click("#schedule")
        check_paint(page, "#tracks")
        scale = page.inner_text("#scale")
        page.click("#plus")
        assert page.inner_text("#scale") != scale
        page.click("#center")
        expect(page.locator("#scale")).to_have_text(scale)
        page.click("#request")
        page.fill("#rid", "212")
        page.fill("#tok", "64")
        page.click("#go")
        expect(page.locator("#life")).to_be_visible()
        for side, lane in enumerate(("A0", "A2")):
            cells = page.locator("#tokenStats tbody tr").nth(side).locator("td").all_inner_texts()
            assert cells[1:3] == ["64", lane], cells
        check_paint(page, "#intervals")
        page.click('[data-open="schedule"]')
        for side in (0, 1):
            page.select_option("#side", str(side))
            expect(page.locator("#rep option")).to_have_count(side+2)
            for w in range(side+2):
                page.select_option("#rep", str(w))
                page.fill("#step", "0")
                page.press("#step", "Enter")
                page.locator("#step").blur()
                page.click("#next")
                expect(page.locator("#step")).to_have_value("1")
                page.click("#prev")
                expect(page.locator("#step")).to_have_value("0")
        page.select_option("#layer", "36")
        expect(page.locator("#layers button")).to_have_count(36)
        page.locator("#layers button").nth(6).click()
        expect(page.locator("#layer")).to_have_value("7")
        page.click("#overview")
        check_paint(page, "#wip")
        prev = page.input_value("#cursor")
        page.locator("#wip").click(position={"x": 270, "y": 94})
        assert page.input_value("#cursor") != prev
        expect(page.locator("#active")).to_be_visible()
        print("PASS seed", seed, flush=True)
    page.click("#median")
    check_metrics(page, [{k: median(v[i][k] for v in values.values())
                          for k in ("tps", "tps_user", "ttft_ms", "c_mean", "tpot_ms", "e2e_ms")}
                         for i in range(2)])
    page.click("#round")
    for width in (320, 375, 600, 768, 1024, 1366):
        page.set_viewport_size({"width": width, "height": 920})
        for view in ("schedule", "request", "overview"):
            page.click("#"+view)
            page.evaluate("() => new Promise(done => requestAnimationFrame(()=>requestAnimationFrame(done)))")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth+1"), (view, width)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("page", type=Path)
    path = parser.parse_args(argv).page.resolve()
    values = reference(path)
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        try:
            page = browser.new_page(offline=True, viewport={"width": 1366, "height": 980})
            page.set_default_timeout(7000)
            page.on("pageerror", lambda exc: errors.append(str(exc)))
            page.on("request", lambda req: errors.append(req.url[:140])
                    if req.url != path.as_uri() else None)
            page.on("console", lambda msg: errors.append(msg.text[:240]) if msg.type == "error" else None)
            page.goto(path.as_uri(), timeout=30000)
            exercise(page, values)
        finally:
            browser.close()
            if errors:
                raise AssertionError(errors)
    print("PASS offline. 5 seeds, 2 layouts, 3 views, 6 viewport widths, no external requests or script errors.")


if __name__ == "__main__":
    main()
