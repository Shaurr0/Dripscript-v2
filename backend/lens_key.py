"""Windows user-scoped credential storage. No key in arguments or browser."""
import ctypes as c
from pathlib import Path
import tempfile

FILE = Path(__file__).parent.parent / "data/serpapi.dpapi"


class Blob(c.Structure):
    _fields_ = [("size", c.c_uint32), ("ptr", c.c_void_p)]


def crypt(data, protect):
    buf = c.create_string_buffer(data)
    source, result = Blob(len(data), c.addressof(buf)), Blob()
    api = c.windll.crypt32
    fn = api.CryptProtectData if protect else api.CryptUnprotectData
    if not fn(c.byref(source), None, None, None, None, 1, c.byref(result)):
        raise OSError("Could not access Windows key storage.")
    try:
        return c.string_at(result.ptr, result.size)
    finally:
        c.windll.kernel32.LocalFree(c.c_void_p(result.ptr))


def load_key():
    return crypt(FILE.read_bytes(), False).decode()



def save_key(key):
    key = key.strip()
    if not key or not key.isascii() or not key.isprintable() or " " in key:
        raise ValueError("Paste only the private key, without spaces or line breaks.")
    encrypted = crypt(key.encode(), True)
    if crypt(encrypted, False).decode() != key:
        raise OSError("Encryption failed")
    FILE.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(dir=FILE.parent, delete=False) as tmp:
        tmp.write(encrypted)
    Path(tmp.name).replace(FILE)


def setup(root):
    import tkinter as tk
    from tkinter import ttk, messagebox
    root.title("DripScript | SerpApi setup")
    box = ttk.Frame(root, padding=22)
    box.pack(fill="both", expand=True)
    ttk.Label(box,text="SerpApi private key",font=("Segoe UI",15,"bold")).pack(anchor="w")
    ttk.Label(box,text="Paste your key here. It stays encrypted on this Windows account.").pack(pady=10)
    entry = ttk.Entry(box,show="*",width=48)
    entry.pack(fill="x",ipady=5)
    status = tk.StringVar(value="Use Ctrl+V or click Paste.")
    ttk.Label(box,textvariable=status).pack(anchor="w",pady=10)

    def paste(event=None):
        try:
            value = root.clipboard_get().strip()
            if not value:
                raise tk.TclError()
        except tk.TclError:
            status.set("Copy the key as text first, then try again.")
            return "break"
        entry.delete(0,"end")
        entry.insert(0,value)
        entry.focus_set()
        status.set("Pasted. Click Save key to finish.")
        return "break"

    def save(event=None):
        try:
            save_key(entry.get())
        except ValueError as exc:
            status.set(str(exc))
            return
        except OSError:
            status.set("Could not save the encrypted key. Check folder permissions.")
            return
        entry.delete(0,"end")
        messagebox.showinfo("DripScript","Key saved locally. No searches were sent.",parent=root)
        root.destroy()

    ttk.Button(box,text="Paste",command=paste).pack(side="left")
    ttk.Button(box,text="Save key",command=save).pack(side="right")
    entry.bind("<<Paste>>",paste)
    root.bind("<Return>",save)
    root.bind("<Escape>",lambda e:root.destroy())
    entry.focus_set()
    return entry,paste,save


if __name__ == "__main__":
    import tkinter as tk
    root = tk.Tk()
    setup(root)
    root.mainloop()
