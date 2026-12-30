"""Desktop scroll depth and alternatives with mocked outfit responses."""
import os
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect
from tests.test_lens_ui import items

ROOT=Path(__file__).parent.parent

def test_motion_ui():
    looks=[dict(items=[items[i],items[j]],ids=[str(i),str(j)],score=80,breakdown=[],vote=0)
           for i,j in [(0,1),(2,3),(4,1),(0,3)]]
    def serve(route):
        path=urlsplit(route.request.url).path
        if path=="/":return route.fulfill(path=ROOT/"web/index.html")
        if path.startswith("/web/"):return route.fulfill(path=ROOT/path[1:])
        if path=="/api/me":return route.fulfill(json=dict(name="test",sessions=1,lens=True))
        if path=="/api/outfits":return route.fulfill(json=dict(outfits=looks,weather="Cool"))
        route.fulfill(json={})
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page(viewport={"width":1440,"height":900},device_scale_factor=.65,reduced_motion="no-preference")
        page.set_default_timeout(5000)
        page.route("**/*",serve)
        page.goto("http://127.0.0.1:18769/")
        expect(page.locator(".lookPreview")).to_have_count(3)
        page.evaluate("document.fonts.ready")
        assert page.evaluate("Array.from(document.fonts).some(f=>f.family==='Manrope' && f.status==='loaded')")
        expect(page.locator(".band img")).to_have_count(2)
        expect(page.locator(".band button").first).to_have_accessible_name("Swap Grey Sweater")
        def state(y):
            page.evaluate("y=>window.scrollTo(0,y)",y)
            page.wait_for_timeout(300)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            if os.getenv("DS_MOTION_SHOTS") and y in (0,330) and page.evaluate("matchMedia('(prefers-reduced-motion: no-preference)').matches"):
                page.screenshot(path=f"runs/today-{y}.png")
            return page.evaluate("""() => [getComputedStyle(document.querySelector('.cover .ensemble')).transform,
                                        getComputedStyle(document.querySelector('.poster')).translate]""")
        start=state(0)
        middle=state(160)
        end=state(330)
        assert all(len(set(layer))==3 for layer in zip(start,middle,end)),(start,middle,end)
        assert state(0)==start
        page.locator(".lookPreview").first.click()
        expect(page.locator(".cover h1")).to_have_text("Blue T-shirt + Beige Shorts")
        assert page.evaluate("scrollY")==0
        page.emulate_media(reduced_motion="reduce")
        assert state(0)==state(290)==["none","none"]
        del looks[1:]
        page.reload()
        expect(page.locator(".another")).to_be_visible()
        expect(page.locator(".moreLooks")).to_have_count(0)
        browser.close()

if __name__=="__main__":
    test_motion_ui()
