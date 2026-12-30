"""Owner and non-owner wardrobe interactions, fully mocked, no external requests."""
import os
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect

ROOT=Path(__file__).parent.parent
items=[dict(id=str(i),part="Top",labels=dict(Type=kind,Color=color,Brand="Unknown",Pattern="Solid"),
            image=f"/web/demo-{code}.svg?display=true",original=f"/web/demo-{code}.svg",predicted={},alternatives={})
       for i,(code,kind,color) in enumerate([(13089,"Sweater","Grey"),(10257,"Trousers","Black"),(14293,"T-shirt","Blue"),(27623,"Shorts","Beige"),(39781,"Long sleeve tee","White")])]


def test_lens_ui():
    calls=[]
    errors=[]
    def serve(route):
        path=urlsplit(route.request.url).path
        if path=="/":return route.fulfill(path=ROOT/"web/index.html")
        if path.startswith("/web/"):return route.fulfill(path=ROOT/path[1:])
        if path=="/api/me":return route.fulfill(json=dict(name="test",sessions=1,lens=owner))
        if path=="/api/items":return route.fulfill(json=items)
        if path=="/api/outfits":return route.fulfill(json=dict(outfits=[],missing=["Bottom"]))
        if path.endswith("/lens"):
            calls.append(route.request.url)
            assert route.request.method=="POST" and calls[-1].endswith("/0/lens?consent=true")
            if len(calls)==1:return route.fulfill(status=502,json=dict(detail="Try again"))
            return route.fulfill(json=dict(cached=False,matches=[dict(title="Sample sweater",source="example.org",url="https://example.org/",price="₹999")]))
        route.fulfill(json={})
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True)
        for owner in (False,True):
            page=browser.new_page(viewport={"width":1440,"height":900},device_scale_factor=.65)
            page.set_default_timeout(5000)
            page.route("**/*",serve)
            page.on("pageerror",lambda e:errors.append(str(e)))
            page.goto("http://127.0.0.1:18769/")
            page.click("#closet")
            page.wait_for_selector("#grid .card")
            if not owner:
                expect(page.locator(".lensButton:visible")).to_have_count(0)
                page.locator("#grid .card").first.click()
                expect(page.locator(".lensButton:visible")).to_have_count(0)
                page.close()
                continue
            grid=page.locator("#grid .lensButton").first
            expect(grid).to_be_visible()
            if os.getenv("DS_LENS_SHOTS"):page.screenshot(path="runs/lens-grid.png")
            grid.click()
            expect(page.locator(".lensPreview")).to_have_attribute("src",items[0]["original"])
            page.get_by_text("Cancel",exact=True).last.click()
            assert not calls
            page.locator("#grid .card").first.click()
            page.locator(".preview .lensButton").click()
            search=page.locator(".lensDialog .primary")
            expect(search).to_be_enabled()
            if os.getenv("DS_LENS_SHOTS"):page.screenshot(path="runs/lens-confirm.png")
            search.click()
            expect(search).to_have_text("Share photo & retry")
            search.click()
            expect(page.locator(".lensDialog a")).to_contain_text("Sample sweater")
            page.locator(".lensDialog .outline").click()
            expect(page.locator("#modal")).to_be_visible()
            assert len(calls)==2
        browser.close()
    assert not errors,errors
    print("Lens UI passed")


if __name__=="__main__":
    test_lens_ui()

