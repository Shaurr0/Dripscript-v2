"""Desktop integration smoke test. Uses a disposable server and test account only."""
import os, secrets, tempfile, threading, time
from pathlib import Path
from playwright.sync_api import sync_playwright, expect
import uvicorn
from unittest.mock import patch


def walkthrough(browser, root, invite=None, light=False):
    page=browser.new_page(viewport={"width":1440,"height":900},device_scale_factor=.65)
    page.set_default_timeout(110000)
    errors=[]
    page.on("pageerror",lambda e:errors.append(str(e)))
    page.on("response",lambda r:print("HTTP",r.status,r.url.split("?")[0].split("/")[-1],flush=True) if r.status>=400 else None)
    def shot(name):
        page.wait_for_timeout(400)
        if os.getenv("DS_SCREENSHOTS"):
            page.screenshot(path=str(Path(os.environ["DS_SCREENSHOTS"])/(name+".png")))
        assert not errors,errors
        print(name,flush=True)
    page.goto(root)
    shot("login")
    page.click("#switch")
    page.fill("#name","desktoptest")
    if invite:page.fill("#code",invite)
    page.fill("#password",secrets.token_hex(16))
    page.click("#submit")
    page.wait_for_selector(".welcome",timeout=15000)
    shot("welcome")
    if not light:
        page.click(".demo")
        page.wait_for_selector(".cover,.empty")
        shot("today-demo")
        assert page.locator(".cover").count(),page.locator("#stage").inner_text()
        for n in (0,1,2):
            old=page.locator(".clothes img").evaluate_all("nodes=>nodes.map(n=>n.src)")
            page.locator(".band button").nth(n).click()
            page.locator("#options button").nth(1).click()
            if n==0:shot("swap")
            page.click("#usePiece")
            now=page.locator(".clothes img").evaluate_all("nodes=>nodes.map(n=>n.src)")
            assert [i for i in range(3) if old[i]!=now[i]]==[n]
        page.click(".why")
        expect(page.locator("#bodyInfo")).to_contain_text("Learned pairing")
        page.click("#dismissInfo")
        page.click(".votes button:first-child")
        expect(page.locator(".context small")).to_contain_text("Saved")
        page.click(".collection")
        page.wait_for_selector(".welcome")
        page.click("#add")
        page.set_input_files("#photo",str(Path(__file__).parent.parent/"runs/sample.jpg"))
        assert page.locator("#mode").count()==0
        page.click("#scan")
        page.wait_for_selector(".review, #notice:not(:empty)")
        assert page.locator(".review").count(),page.locator("#notice").inner_text()
        shot("review")
        page.locator(".askPiece").first.click()
        page.locator(".chatIdeas button").first.click()
        page.wait_for_selector(".pieceChat button.primary:enabled")
        assert "Checking your wardrobe" not in page.locator(".chatLog").inner_text()
        shot("scan-chat")
        page.locator(".pieceChat .link").click()
        assert page.locator(".preview nav").count()
        page.click(".preview nav button:last-child")
        page.click(".preview nav button:first-child")
        # Auto can yield several independent reviews from a single upload.
        count=page.locator(".review").count()
        for remaining in range(count-1,-1,-1):
            page.locator(".review .editor .primary").first.click()
            expect(page.locator(".review")).to_have_count(remaining,timeout=20000)
        expect(page.locator("#grid .card")).to_have_count(count,timeout=20000)
        page.wait_for_selector("#grid .card",timeout=20000)
        shot("wardrobe")
        page.click("#grid .card")
        shot("item")
        page.locator(".askPiece").first.click()
        page.locator(".chatIdeas button").first.click()
        page.wait_for_selector(".pieceChat button.primary:enabled")
        if count>=3:page.wait_for_selector(".chatPieces img", timeout=10000)
        shot("saved-chat")
        page.locator(".pieceChat .link").click()
        page.click("#close")
        page.click("#looks")
        page.select_option("#source","demo")
        page.wait_for_selector("#ideas article")
        page.fill("#ask input","What goes with my blue jeans?")
        page.click("#ask button")
        page.wait_for_selector("#response strong")
        shot("stylist")
        page.click("#lab")
        page.select_option("#collection","demo")
        page.click("[data-mode=pack]")
        page.click("#analyze")
        page.wait_for_selector("#report .ensemble")
        shot("trip")
        page.click("[data-mode=stats]")
        page.wait_for_selector("#report select")
        shot("analytics")
    page.click("#account")
    page.click("#logout")
    page.wait_for_selector("#auth")
    assert not errors,errors
    print("Desktop navigation and private sign-out passed")


def local():
    from backend import wardrobe
    if wardrobe.storage.DSN or wardrobe.storage.REDIS or wardrobe.accounts.PILOT:
        raise RuntimeError("Use a disposable local instance")
    # The owner uses a separate review database. Keep it in the same
    # temporary directory as the test accounts and encryption key.
    with (
        tempfile.TemporaryDirectory() as temp,
        patch.object(wardrobe.accounts, "HOME", Path(temp)),
        patch.object(wardrobe.feedback, "DB", Path(temp) / "reviews.sqlite3"),
        sync_playwright() as pw,
    ):
        server=uvicorn.Server(uvicorn.Config(wardrobe.app,host="127.0.0.1",port=18768,log_level="error"))
        thread=threading.Thread(target=server.run,daemon=True)
        thread.start()
        try:
            while not server.started:
                assert thread.is_alive()
                time.sleep(.1)
            browser=pw.chromium.launch(channel="msedge",headless=True)
            try:walkthrough(browser,"http://127.0.0.1:18768",light=bool(os.getenv("DS_LIGHT_TEST")))
            finally:browser.close()
        finally:
            server.should_exit=True
            thread.join(timeout=15)


if __name__=="__main__":
    local()
