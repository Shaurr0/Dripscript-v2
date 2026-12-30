"""Inventory only public training inputs. Never traverse account folders."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from collections import Counter
import zipfile
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT/"data"
REPORT=ROOT/"reports/dataset-manifest.json"
CATALOG=["train-00000-of-00002-6cff4c59f91661c3.parquet","train-00001-of-00002-bb459e5ac5f01e71.parquet"]
LOGOS=["logos.parquet","logos2.parquet"]
SPLITS=("train","valid","test")
FILES=CATALOG+LOGOS+["polyvore/"+name for name in
    ("images.zip","categories.csv","polyvore_item_metadata.json","train.json","valid.json","test.json")]


def fingerprint(path):
    with path.open("rb") as stream:
        return dict(bytes=path.stat().st_size,sha256=hashlib.file_digest(stream,"sha256").hexdigest())


def parquet(files):
    seen=set()
    counts=Counter()
    rows=0
    for name in files:
        source=pq.ParquetFile(DATA/name)
        column="articleType" if name in CATALOG else "objects"
        for batch in source.iter_batches(128,columns=[column,"image"]):
            for row in batch.to_pylist():
                raw=row["image"]["bytes"]
                if not raw:raise ValueError("Missing image in "+name)
                seen.add(hashlib.sha256(raw).digest())
                rows+=1
                if column=="articleType":counts[str(row[column])]+=1
                else:counts.update(str(c) for c in set(row[column]["category"]))
    return dict(rows=rows,duplicate_image_bytes=rows-len(seen),label_count=len(counts),
                examples_per_label=dict(sorted(counts.items())))


def polyvore():
    folder=DATA/"polyvore"
    with zipfile.ZipFile(folder/"images.zip") as z:
        ids={Path(f).stem for f in z.namelist() if not f.startswith("__MACOSX")
             and f.lower().endswith((".jpg",".jpeg",".png"))}
        bad=z.testzip()
        if bad:raise ValueError("Damaged archive entry")
    metadata=set(json.loads((folder/"polyvore_item_metadata.json").read_text()))
    splits={}
    counts={}
    for name in SPLITS:
        rows=json.loads((folder/(name+".json")).read_text())
        keys={i["item_id"] for row in rows for i in row["items"]}
        splits[name]=keys
        counts[name]=dict(outfits=len(rows),items=len(keys),missing_photo=len(keys-ids),
                          missing_metadata=len(keys-metadata))
    overlap={a+"_"+b:len(splits[a]&splits[b]) for a,b in itertools.combinations(SPLITS,2)}
    return dict(archive_images=len(ids),splits=counts,raw_item_overlap=overlap)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--record",action="store_true",help="Explicitly replace the reference manifest")
    args=parser.parse_args()
    missing=[name for name in FILES if not (DATA/name).is_file()]
    if missing:raise SystemExit("Missing inputs: "+", ".join(missing))
    files={name:fingerprint(DATA/name) for name in FILES}
    if not args.record:
        baseline=json.loads(REPORT.read_text())["files"]
        changed=[k for k,v in files.items() if baseline.get(k)!=v]
        if changed:raise SystemExit("Changed inputs: "+", ".join(changed))
        print("Verified",len(files),"dataset files")
        return
    report=dict(files=files,catalog=parquet(CATALOG),logos=parquet(LOGOS),polyvore=polyvore())
    REPORT.write_text(json.dumps(report,indent=2)+"\n")
    for key in ("catalog","logos","polyvore"):
        print(key,{k:v for k,v in report[key].items() if k!="examples_per_label"})


if __name__=="__main__":main()
