"""Windows only. Test the actual launcher on a separate throwaway Compose project."""
import os
from pathlib import Path
import secrets
import subprocess
from tempfile import TemporaryDirectory
from unittest.mock import patch

from backend import pilot

def smoke():
    from playwright.sync_api import sync_playwright,expect
    project="dscheck"+secrets.token_hex(10)
    with TemporaryDirectory() as tmp,patch.object(pilot,"PROJECT",project),patch.object(
            pilot,"KEY",Path(tmp)/"test.dpapi"):
        pg,app=pilot.credentials(True)
        assert pilot.credentials(False)==[pg,app]
        env=dict(os.environ,PG_PASSWORD=pg,APP_PASSWORD=app,DS_PORT=pilot.PORT)
        compose=["docker","compose","-p",project,"-f","compose.yaml","-f","compose.pilot.yaml"]
        try:
            pilot.run("start")
            code=subprocess.check_output(compose+["exec","-T","web","python","-c",
                "from backend import accounts;print(accounts.issue_invite())"],cwd=pilot.ROOT,env=env,text=True).strip()
            with sync_playwright() as pw:
                browser=pw.chromium.launch(channel="msedge",headless=True)
                page=browser.new_page()
                page.goto("http://127.0.0.1:"+pilot.PORT+"/")
                page.click("#switch")
                expect(page.locator("#codeTitle")).to_have_text("One-time invitation code")
                page.fill("#name","pilot-test")
                page.fill("#password",secrets.token_hex(16))
                page.fill("#code",code)
                page.click("#submit")
                page.click("#account")
                expect(page.locator("#logout")).to_contain_text("pilot-test")
                page.click("#logout")
                expect(page.locator("#auth")).to_be_visible()
                browser.close()
            pilot.run("stop")
            print("Disposable private launch, invitation, sign-in and sign-out passed.")
        finally:
            subprocess.run(compose+["down","--volumes"],cwd=pilot.ROOT,env=env,check=True)

if __name__=="__main__":smoke()
