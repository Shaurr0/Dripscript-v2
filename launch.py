import os
import threading
import time
import webbrowser
import uvicorn
from backend.wardrobe import app,accounts

if __name__=="__main__":
    os.environ.setdefault("DS_PRELOAD_SCANNER","1")
    server=uvicorn.Server(uvicorn.Config(app,host="127.0.0.1",port=8765,access_log=False,proxy_headers=False))
    def open_when_ready():
        while not server.started:
            time.sleep(.15)
        webbrowser.open("http://127.0.0.1:8765/"+accounts.owner_setup())
    threading.Thread(target=open_when_ready,daemon=True).start()
    server.run()
