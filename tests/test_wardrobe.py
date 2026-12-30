import os
if os.getenv('DS_POSTGRES') or os.getenv('DS_REDIS'):
    raise RuntimeError('Run this test without external storage configured')
from backend import wardrobe
import threading, tempfile, time, uvicorn
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


def label():
    from PIL import Image,ImageFont,ImageDraw
    import io
    im=Image.new("RGB",(650,400),"white")
    d=ImageDraw.Draw(im)
    for i,s in enumerate(["BRAND: NORTH BAY","SIZE: XL","MADE IN INDIA","80% COTTON","20% POLYESTER"]):
     d.text((45,25+70*i),s,font=ImageFont.truetype("C:/Windows/Fonts/arial.ttf",44),fill="black")
    b=io.BytesIO()
    im.save(b,"PNG")
    return b.getvalue()


def test_ui():
    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        wardrobe.accounts.HOME=Path(temp)
        wardrobe.accounts.USER.set('owner')
        wardrobe.feedback.DB = Path(temp)/"reviews.sqlite3"
        server = uvicorn.Server(uvicorn.Config(wardrobe.app,host="127.0.0.1",port=18763,log_level="error"))
        thread=threading.Thread(target=server.run,daemon=True)
        thread.start()
        while not server.started:
            assert thread.is_alive()
            time.sleep(.1)
        browser=pw.chromium.launch(channel="msedge",headless=True)
        page=browser.new_page()
        errors=[]
        page.on("pageerror",lambda e:errors.append(e.stack))
        page.goto("http://127.0.0.1:18763" + wardrobe.accounts.owner_setup())
        page.fill("#name","testowner")
        owner_password=wardrobe.secrets.token_hex(16)
        page.fill("#password",owner_password)
        page.click("#submit")
        page.wait_for_selector("#account")
        def click(label):
            page.get_by_role("button",name=label,exact=True).click(timeout=60000)
        page.locator("#add").click()
        page.locator("#photo").set_input_files(str(wardrobe.ROOT/"runs/sample.jpg"))
        assert page.locator("#mode").count()==0
        click("Scan locally")
        expect(page.locator("#title")).to_have_text("Review your scan",timeout=90000)
        expect(page.locator("#reviews")).to_contain_text("Category model")
        assert not wardrobe.items()
        click("Save to wardrobe")
        page.locator(".card").click()
        page.locator("#close").click()
        page.click("#account")
        page.locator("#logout").click()
        page.wait_for_selector("#switch")
        page.click("#switch")
        page.fill("#name","userb")
        page.fill("#password",wardrobe.secrets.token_hex(16))
        page.click("#submit")
        page.wait_for_selector("#account")
        page.click("#closet")
        expect(page.locator("#count")).to_contain_text("first garment")
        page.click("#account")
        page.click("#logout")
        page.wait_for_selector("#switch")
        page.fill("#name","testowner")
        page.fill("#password",owner_password)
        page.click("#submit")
        page.click("#closet")
        page.locator(".card").click()
        page.get_by_text("Local analysis and tag scan").click()
        page.get_by_text("More details",exact=True).click()
        from backend.local_vlm import vision_name
        for button,expected in [("Find logos","Coverage"),("Check type","FashionCLIP"),("Describe",vision_name())]:
            click(button)
            expect(page.locator("#reviews .local-tools").first).to_contain_text(expected,timeout=120000)
            print(page.locator("#reviews .local-tools").first.inner_text()[-160:],flush=True)
        page.locator("#reviews .fields input").first.fill("TestBlue")
        page.locator(".tag-reader input").set_input_files(dict(name="care.png",mimeType="image/png",buffer=label()))
        page.locator(".tag-reader button").filter(has_text="Made in").click()
        expect(page.get_by_label("Made in",exact=True)).to_have_value("INDIA")
        expect(page.get_by_label("Brand",exact=True)).to_have_value("Unknown")
        page.get_by_label("Brand",exact=True).fill("SampleBrand")
        click("Save changes")
        expect(page.locator(".meta")).to_contain_text("TestBlue")
        page.reload()
        page.click("#closet")
        assert wardrobe.items()[0]["labels"]["Made in"]=="INDIA"
        page.select_option("#method","search")
        page.fill("#search","casual tee")
        expect(page.locator("#count")).to_contain_text("Closest matches",timeout=30000)
        page.fill("#search","samplebrand")
        page.select_option("#method","items")
        expect(page.locator(".meta")).to_contain_text("SampleBrand")
        page.fill("#search","testblue")
        expect(page.locator(".card")).to_have_count(1)
        click("Bottoms")
        expect(page.locator(".card")).to_have_count(0)
        click("Tops")
        for action in ("Restore","Delete permanently"):
            page.locator(".card").click()
            page.locator("#reviews").get_by_role("button",name="Archive",exact=True).click()
            expect(page.locator(".card")).to_have_count(0)
            page.click("#archive")
            page.locator(".card").click()
            page.once("dialog",lambda dialog:dialog.accept()) if action=="Delete permanently" else None
            click(action)
            expect(page.locator(".card")).to_have_count(0)
            page.click("#closet")
        assert not wardrobe.items() and not wardrobe.items(archived=True)
        page.click("#account")
        page.fill("#current",owner_password)
        page.click("#apply")
        expect(page.locator("#recoveryCode")).to_be_visible()
        code=page.input_value("#recoveryCode")
        assert len(code)>=32
        page.click("#dismiss")
        expect(page.locator("#recoveryCode")).to_have_value("")
        page.click("#account")
        page.click("#logout")
        page.click("#recover")
        page.fill("#name","testowner")
        page.fill("#code",code)
        password=wardrobe.secrets.token_hex(16)
        page.fill("#password",password)
        page.click("#submit")
        page.click("#account")
        expect(page.locator("#sessionInfo")).to_contain_text("No recovery code")
        page.select_option("#operation","password")
        page.fill("#current",password)
        page.fill("#replacement",owner_password)
        page.click("#apply")
        page.wait_for_selector("#switch")
        assert not errors,errors
        browser.close()
        server.should_exit=True
        thread.join()
        print("Wardrobe UI passed")


if __name__=="__main__":
    test_ui()
