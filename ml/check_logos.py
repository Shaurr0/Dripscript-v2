from pathlib import Path
import json
import subprocess
import sys

ROOT=Path(__file__).resolve().parent.parent


def check():
    for folder in ("detection","detection_extra"):
        labels=ROOT/"data"/folder/"labels/val"
        by_class={}
        for path in sorted(labels.glob("*.txt")):
            for row in path.read_text().splitlines():
                by_class.setdefault(int(row.split()[0]),path.stem)
        print(folder,len(by_class),flush=True)
        for category in ([4] if folder=="detection" else [9,10,11]):
            data=(ROOT/"data"/folder/"images/val"/(by_class[category]+".jpg")).read_bytes()
            result=subprocess.run([sys.executable,"-m","backend.inspect_local","logo"],input=data,
                                  capture_output=True,check=True)
            print(category,json.loads(result.stdout.splitlines()[-1])["logos"],flush=True)


if __name__=="__main__":
    check()
