import os
import sys
from pathlib import Path

# Only Photo Lab uses the lightweight CPU packages. Training keeps CUDA.
cpu = Path(__file__).resolve().parent.parent / ".venv" / "cpu"
if (cpu / "torch" / "__init__.py").exists():
    sys.path.insert(0, str(cpu))
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "4"

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from backend import feedback
from PIL import Image, ImageTk, ImageOps
from backend.palette import remove, colors, estimate
from backend.garment_masks import parse, garment_colors


bg, lime = "#152b26", "#c4f894"
app = tk.Tk()
app.title("DripScript / Photo lab")
app.configure(bg=bg)
left = tk.Frame(app,bg=bg)
left.pack(side="left",padx=8)
right = tk.Frame(app,bg=bg)
right.pack(side="left",padx=12,fill="y")
mode = tk.StringVar(value="Outfit")
full = tk.BooleanVar()
result = tk.StringVar(value="Choose a photo to begin")
image = None
cut = None
parsed = None
show_cut = tk.BooleanVar(value=True)
waist = .53


def clear_review():
    for child in tabs.winfo_children():
        child.destroy()
    status.set("Scan a photo to review its labels.")


def add_review(record):
    panel = ttk.Frame(tabs,padding=10)
    tabs.add(panel,text="  "+record["part"]+"  ")
    fields = {}
    for i,(key,value) in enumerate(record["predicted"].items()):
        alt = record["alternatives"].get(key)
        ttk.Label(panel,text=key).grid(row=2*i,column=0,sticky="w",padx=4)
        box = ttk.Combobox(panel,values=record["menus"][key]+["Unknown"],width=24)
        box.set(value)
        box.grid(row=2*i,column=1,pady=2)
        fields[key] = box
        if alt:
            ttk.Label(panel,text="Close alternative · "+alt,foreground="#765012").grid(
                row=2*i+1,column=1,sticky="w")
    def submit():
        try:
            labels = {k:box.get().strip() for k,box in fields.items()}
            count = feedback.save(record,labels)
            edits = sum(labels[k]!=v for k,v in record["predicted"].items())
            status.set(f'{record["part"]} saved · {edits} changes · {count} local examples')
        except Exception as exc:
            messagebox.showerror("Could not save review",str(exc))
    ttk.Button(panel,text="Save crop + reviewed labels",command=submit).grid(
        row=2*len(fields),columnspan=2,pady=10,sticky="ew")


def redraw(event=None):
    global waist, parsed
    if image is None:
        return
    if event and mode.get()=="Outfit":
        parsed = None
        waist = max(.05,min(.95,(event.y-preview.offset)/preview.height))
    clear_review()
    preview.delete("split")
    if mode.get()=="Outfit":
        y = preview.offset + waist*preview.height
        preview.create_line(0,y,380,y,fill=lime,width=2,dash=(6,4),tags="split")
    for chip in chips:
        chip.pack_forget()
    result.set("Select Scan to update")


def run():
    if image is None:
        return
    result.set("Scanning locally…")
    clear_review()
    app.update_idletasks()
    try:
        split = waist if mode.get()=="Outfit" else None
        for chip in chips:
            chip.pack_forget()
        palette = garment_colors(image,parsed) if split and parsed else colors(cut or image,split)
        for i,(label,hexcode) in enumerate(palette):
            prefix = ["Top · ","Bottom · "][i] if split else ""
            chips[i].configure(text=f"{prefix}{label}  {hexcode}",highlightbackground=hexcode)
            chips[i].pack(side="left",padx=4)
        from backend.attributes import attributes
        rows = []
        for record in attributes(image,mode.get(),waist,full.get(),palette,cut):
            add_review(record)
            values = record["predicted"]
            rows.append(record["part"]+" · "+values["Type"])
            if "Cut" in values:
                rows.append("Cut · "+values["Cut"])
        text = "\n".join(rows)
        status.set("Review each tab separately. Nothing saved yet.")
        result.set(text if cut else text+"\nMask unavailable · Background included")
    except Exception as exc:
        if isinstance(exc, MemoryError) or any(word in str(exc).lower() for word in
                ("1455","out of memory","paging file","bad allocation","allocate memory")):
            result.set("Low memory · Classification paused\nClose unused apps and select Scan again")
            return
        result.set("Scan failed")
        messagebox.showerror("Scan failed",str(exc))


def choose():
    global image, waist, cut, parsed
    path = filedialog.askopenfilename(filetypes=[("Photos","*.jpg *.jpeg *.png *.webp")])
    if not path:
        return
    try:
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except OSError as exc:
        messagebox.showerror("Cannot open image",str(exc))
        return
    full.set(False)
    waist = .53
    image.thumbnail((1600,1600))
    try:
        cut = remove(image)
    except Exception as exc:
        cut = None
        messagebox.showwarning("Background removal unavailable",str(exc))
    parsed = parse(image) if mode.get()=="Outfit" else None
    waist = parsed["split"] if parsed else estimate(cut)
    display()
    redraw()
    run()


def display():
    if image is None:
        return
    thumb = (cut if show_cut.get() and cut else image).copy()
    thumb.thumbnail((380,235))
    preview.height = thumb.height
    preview.offset = (235-thumb.height)/2
    preview.photo = ImageTk.PhotoImage(thumb)
    preview.delete("all")
    preview.create_image(190,117,image=preview.photo)
    if mode.get()=="Outfit":
        y = preview.offset + waist*preview.height
        preview.create_line(0,y,380,y,fill=lime,width=2,dash=(6,4),tags="split")


def row():
    frame = tk.Frame(left,bg=bg)
    frame.pack(pady=5)
    return frame


tk.Label(left,text="DRIPSCRIPT    /    PHOTO LAB",font=("Segoe UI",13),bg=bg,fg=lime).pack(pady=10)
bar = row()
for name in ["Outfit","Top","Bottom","Single item"]:
    tk.Radiobutton(bar,text=name,variable=mode,value=name,command=redraw,
                   indicatoron=False,selectcolor=lime,padx=10,pady=4).pack(side="left")
preview = tk.Canvas(left,width=380,height=235,bg="#10201d",highlightthickness=0)
preview.pack()
preview.bind("<Button-1>",redraw)
preview.bind("<B1-Motion>",redraw)
tk.Label(left,text="Outfit mode · Click the waistline, then Scan",bg=bg,fg="white").pack()
tk.Checkbutton(left,text="Both legs and hems are visible · Estimate cut",variable=full,
               bg=bg,fg=lime,selectcolor=bg,command=redraw).pack(pady=4)
tk.Checkbutton(left,text="Preview cutout",variable=show_cut,command=display,
               bg=bg,fg=lime,selectcolor=bg).pack()
actions = row()
for title,fn in [("Choose photo",choose),("Scan",run)]:
    tk.Button(actions,text=title,command=fn,bg=lime,padx=20,pady=5).pack(side="left",padx=4)
tk.Label(left,textvariable=result,font=("Segoe UI",12),height=4,width=49,wraplength=430,bg=bg,fg="white").pack()
swatches = row()
chips = [tk.Label(swatches,bg=bg,fg="white",highlightthickness=5,padx=6,pady=2) for _ in range(2)]
tk.Label(right,text="REVIEW   /   ATTRIBUTES",font=("Segoe UI",13),bg=bg,fg=lime).pack(pady=10)
tk.Label(right,text="Edit suggestions or choose Unknown.\nStyle and season are manual labels.",bg=bg,fg="white").pack()
tabs = ttk.Notebook(right,width=325)
tabs.pack(pady=8,fill="x")
status = tk.StringVar(value="Scan a photo to review its labels.")
tk.Label(right,textvariable=status,bg=bg,fg=lime,wraplength=320).pack()
tk.Label(right,text="Saves this region locally, including any face or background.\nRescanning discards unsaved edits.",wraplength=320,bg=bg,fg="#bbcfc6").pack(pady=6)
if __name__ == "__main__":
    app.mainloop()
