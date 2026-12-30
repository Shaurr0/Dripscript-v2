"""Browser regression for stable looks, mixed crops, swaps and recovery."""
from pathlib import Path
from urllib.parse import urlsplit
from playwright.sync_api import sync_playwright, expect
from PIL import Image
from io import BytesIO
import os

ROOT=Path(__file__).parent.parent

def test_today():
    def demo(code,kind,color):
        return dict(id="demo-"+code,image="/api/demo/demo-"+code,labels=dict(Type=kind,Color=color))
    a=demo("13089","Sweater","Grey")
    b=demo("39386","Jeans","Blue")
    c=demo("39988","Sneakers","White")
    d=demo("14293","T-shirt","Blue")
    def look(*items):
        return dict(items=items,ids=[x["id"] for x in items],score=80,breakdown=[],vote=0)
    first=look(a,b,c)
    second=look(d,b,c)
    looks=[first,second]
    def serve(route):
        path=urlsplit(route.request.url).path
        if path=="/":return route.fulfill(path=ROOT/"web/index.html")
        if path.startswith("/web/"):return route.fulfill(path=ROOT/path[1:])
        if path=="/api/me":return route.fulfill(json=dict(name="test",sessions=1,lens=True))
        if path=="/api/outfits":
            ai=route.request.post_data_json["ai"]
            return route.fulfill(json=dict(outfits=looks[::-1] if ai else looks,weather="Cool"))
        if path=="/api/outfits/swap":return route.fulfill(json=dict(outfits=[second]))
        if path=="/tiny":
            buf=BytesIO()
            Image.new("RGBA",(60,70),"grey").save(buf,format="PNG")
            return route.fulfill(body=buf.getvalue(),content_type="image/png")
        if path=="/broken":return route.fulfill(status=404,body="")
        route.fulfill(json={})
    with sync_playwright() as pw:
        browser=pw.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page(viewport={"width":1440,"height":900},device_scale_factor=.75)
        page.set_default_timeout(5000)
        page.route("**/*",serve)
        def shot(name):
            page.wait_for_timeout(450)
            assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
            if os.getenv("DS_MOTION_SHOTS"):page.screenshot(path="runs/"+name+".png")
        page.goto("http://127.0.0.1:18769/")
        page.wait_for_selector(".settled")
        expect(page.locator(".cover h1")).to_contain_text("Grey Sweater")
        shot("today-polished")
        page.click(".another")
        expect(page.locator(".another")).to_be_focused()
        page.click(".previous")
        expect(page.locator(".previous")).to_be_focused()
        page.locator(".band button").first.click()
        option=page.locator("#options button").nth(1)
        option.click()
        expect(page.locator(".band strong").first).to_have_text("Blue T-shirt")
        expect(page.locator(".cover .top")).to_have_attribute("src","/web/"+d["id"]+".svg")
        shot("today-swap")
        page.click("#cancelSwap")
        expect(page.locator(".band strong").first).to_have_text("Grey Sweater")
        page.locator(".band button").first.click()
        option.click()
        page.click("#usePiece")
        expect(page.locator(".band button").first).to_be_focused()
        expect(page.locator(".band strong").first).to_have_text("Blue T-shirt")
        for width,height in [(1024,768),(390,844)]:
            page.set_viewport_size(dict(width=width,height=height))
            shot("today-"+str(width))
        page.set_viewport_size(dict(width=1440,height=900))
        second=look(dict(d,id="original",image="/web/demo-14293.svg"),b,c)
        page.reload()
        page.wait_for_selector(".settled")
        page.locator(".band button").first.click()
        option.click()
        expect(page.locator(".cover .top.uncut")).to_be_visible()
        page.click("#usePiece")
        expect(page.locator(".cover .top.uncut")).to_be_visible()
        expect(page.locator(".band .rescan")).to_be_hidden()
        # Two different pairs of shoes must be distinguishable in every view.
        other=demo("9036","Loafers","Black")
        looks[:]=[first,look(a,b,other)]
        page.reload()
        page.wait_for_selector(".settled")
        expect(page.locator(".lookPreview")).to_contain_text("Black Loafers")
        page.locator(".another").focus()
        page.keyboard.press("Enter")
        expect(page.locator(".shoeLine")).to_have_text("With black loafers")
        expect(page.locator("#lookAnnouncement")).to_contain_text("Black Loafers")
        expect(page.locator(".changedPiece")).to_have_count(1)
        expect(page.locator(".clothes .unchanged")).to_have_count(2)
        def motion():
            return page.evaluate("""() => [
              getComputedStyle(document.querySelector('.clothes .shoes')).animationName,
              getComputedStyle(document.querySelector('.changedPiece'),'::after').animationName,
              getComputedStyle(document.querySelector('.clothes .top')).animationName]""")
        assert motion()==["pieceIn","markPiece","none"]
        page.emulate_media(reduced_motion="reduce")
        assert motion()==["none"]*3
        page.emulate_media(reduced_motion="no-preference")
        looks[:]=[look(a,b,dict(c,id="low",image="/tiny")),first]
        page.reload()
        page.wait_for_selector(".settled")
        expect(page.locator(".cover .shoes")).to_be_hidden()
        expect(page.locator(".cover .top")).to_be_visible()
        expect(page.locator(".shoeLine")).to_contain_text("Photo too small")
        expect(page.locator(".band .rescan")).to_have_count(1)
        page.click(".band .rescan")
        expect(page.locator("#title")).to_contain_text("White Sneakers")
        expect(page.locator("#notice")).to_contain_text("separate item")
        page.click("#close")
        page.click(".another")
        expect(page.locator(".band .rescan")).to_have_count(0)
        expect(page.locator(".cover .shoes")).to_be_visible()
        looks[:]=[look(dict(a,id="sample",image="/tiny?display=true",original="/web/demo-13089.svg"),b,c)]
        page.reload()
        expect(page.locator(".rescan")).to_be_visible()
        expect(page.locator(".cover .top")).to_have_attribute("src","/web/demo-13089.svg")
        shot("today-fallback")
        looks[:]=[look(*(dict(x,id=str(i),image="/tiny") for i,x in enumerate((a,b,c))))]
        page.reload()
        expect(page.locator(".compactLabels")).to_be_visible()
        shot("today-compact")
        looks[:]=[look(dict(a,id="missing",image="/broken"),b,c)]
        page.reload()
        expect(page.locator(".band .lowQuality .photoMissing")).to_be_visible()
        page.locator(".band .rescan").click()
        expect(page.locator("#upload")).to_be_visible()
        browser.close()

if __name__=="__main__": test_today()
