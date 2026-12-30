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
        page.click("#looks")
        page.fill("#prompt","A casual date, preferably black, no jeans")
        page.locator("#ideas").get_by_text("Try demo wardrobe").click()
        expect(page.locator("#summary")).to_contain_text("16 combinations",timeout=90000)
        first=page.locator("article").first
        first.locator("summary").click()
        expect(first).to_contain_text("Learned pairing")
        assert "Jeans" not in page.locator("#ideas").inner_text()
        page.click("#board summary")
        photos=list(wardrobe.styling.DEMO.glob("*.jpg"))[:2]
        page.locator("#refs").set_input_files(photos)
        page.click("#importRefs")
        expect(page.locator("#gallery img")).to_have_count(2,timeout=30000)
        expect(page.locator("#ideas")).to_contain_text("Style board")
        page.locator("#gallery button").first.click()
        expect(page.locator("#gallery img")).to_have_count(1)
        expect(page.locator("#generate")).to_be_enabled()
        first.get_by_text("Like",exact=True).click()
        expect(first).to_contain_text("Saved")
        page.select_option("#engine","rules")
        expect(page.locator("#summary")).to_contain_text("1 rating")
        page.click("#memory summary")
        page.fill("#prefer","Black")
        page.fill("#avoid","Jeans")
        page.select_option("#occasion","Office")
        page.click("#remember")
        expect(page.locator("#memoryState")).to_contain_text("Memory on")
        page.click("#generate")
        expect(page.locator("#memoryState")).to_contain_text("1 recent")
        page.select_option("#source","mine")
        expect(page.locator("#memoryState")).to_contain_text("Memory off")
        expect(page.locator("#prefer")).to_have_value("")
        page.select_option("#source","demo")
        expect(page.locator("#prefer")).to_have_value("Black")
        page.once("dialog",lambda dialog:dialog.accept())
        page.click("#resetTaste")
        expect(page.locator("#memoryState")).to_contain_text("Memory off")
        expect(page.locator("#summary")).to_contain_text("0 ratings")
        page.locator("#taste summary").click()
        expect(page.locator("#progressTaste")).to_contain_text("0 likes")
        page.check("#unrated")
        page.uncheck("#personalize")
        expect(page.locator("#progressTaste")).to_contain_text("Personalization is off")
        expect(page.locator("#favorRecent")).to_be_disabled()
        page.check("#personalize")
        page.uncheck("#favorRecent")
        expect(page.locator("#progressTaste")).to_contain_text("equal weight")
        expect(page.locator("#ask")).to_be_visible()
        def ask(text,expectation):
            page.fill("#ask input",text)
            page.click("#ask button")
            expect(page.locator("#response")).to_contain_text(expectation,timeout=90000)
        ask("How many black tees do I own?","1 matching item")
        page.click("#remember")
        expect(page.locator("#memoryState")).to_contain_text("Memory on")
        ask("Compare two outfits with my blue jeans","Look 2 pairs")
        ask("Keep the top and swap the jeans","Look 1 pairs")
        assert "Blue Jeans" not in page.locator("#response strong").inner_text()
        page.select_option("#source","mine")
        expect(page.locator("#response")).to_be_empty()
        expect(page.locator("#round")).to_be_empty()
        page.click("#closet")
        expect(page.locator("#stylist")).to_be_hidden()
        assert not errors,errors
        browser.close()
        server.should_exit=True
        worker.join()
        print("Outfits browser test passed")

