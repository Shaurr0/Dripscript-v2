import os
if os.getenv('DS_POSTGRES') or os.getenv('DS_REDIS'):
    raise RuntimeError('Run this test without external storage configured')
"""Browser smoke test with no access to personal garment records."""
import tempfile, threading, time
from pathlib import Path
import uvicorn
from backend import wardrobe
from playwright.sync_api import sync_playwright,expect

if __name__=="__main__":
    with tempfile.TemporaryDirectory() as temp,sync_playwright() as pw:
        wardrobe.accounts.HOME=Path(temp)
        wardrobe.accounts.USER.set('owner')
        wardrobe.feedback.DB=Path(temp)/"empty.sqlite"
        server=uvicorn.Server(uvicorn.Config(wardrobe.app,host="127.0.0.1",port=18767,log_level="error"))
        worker=threading.Thread(target=server.run,daemon=True)
        worker.start()
        while not server.started:
            assert worker.is_alive()
            time.sleep(.1)
        browser=pw.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page()
        errors=[]
        page.on("pageerror",lambda e:errors.append(e.stack))
        page.goto("http://127.0.0.1:18767" + wardrobe.accounts.owner_setup())
        page.fill("#name","testowner")
        page.fill("#password",wardrobe.secrets.token_hex(16))
        page.click("#submit")
        page.wait_for_selector("#account")
        page.set_default_timeout(90000)
        page.click("#lab")
        page.select_option("#collection","demo")
        page.set_input_files("#candidate",str(wardrobe.ROOT/"runs/sample.jpg"))
        page.click("#previewBuy")
        page.wait_for_selector("#attributes input")
        page.click("#analyze")
        page.wait_for_selector("#report h3")
        print(page.inner_text("#report")[:150],flush=True)
        assert not wardrobe.items()
        page.click("[data-mode=pack]")
        page.click("#analyze")
        page.wait_for_selector("#report h3")
        assert "4 / 4" in page.inner_text("#report")
        page.click("[data-mode=stats]")
        page.wait_for_selector("#report select")
        assert page.locator("#report option").count()==8
        page.click("#closet")
        assert not errors,errors
        browser.close()
        server.should_exit=True
        worker.join()
        print("Planner browser test passed")

