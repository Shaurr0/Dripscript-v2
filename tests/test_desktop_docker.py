"""End-to-end click test using the built image and fresh, throwaway volumes."""
import os
import secrets
import subprocess
from pathlib import Path
from playwright.sync_api import sync_playwright
from tests.test_desktop_ui import walkthrough

def verify():
    name="dsdesktop"+secrets.token_hex(8)
    env=dict(os.environ, PG_PASSWORD=secrets.token_hex(32), APP_PASSWORD=secrets.token_hex(32), DS_PORT="0")
    def compose(*args,capture=False):
        cmd=["docker","compose","-p",name,"-f","compose.yaml","-f","compose.pilot.yaml",*args]
        return subprocess.run(cmd,cwd=Path(__file__).parent.parent,env=env,check=True,text=True,
                              stdout=subprocess.PIPE if capture else None).stdout
    try:
        compose("up","--wait","--no-build","--wait-timeout","150")
        url=compose("port","web","8765",capture=True).strip()
        assert url.startswith("127.0.0.1:")
        invite=compose("exec","-T","web","python","-c","from backend import accounts;print(accounts.issue_invite())",capture=True).strip()
        with sync_playwright() as pw:
            browser=pw.chromium.launch(channel="msedge",headless=True)
            try:walkthrough(browser,"http://"+url,invite)
            finally:browser.close()
    finally:
        compose("down","--volumes")

if __name__=="__main__":verify()
