"""Build an isolated offline demo from the existing training catalog."""
import io,json
from pathlib import Path
from PIL import Image
import pyarrow.parquet as pq
folder=Path(__file__).parent.parent/"data"
targets={
 ("Tshirts","Black"):("Top","T-shirt","Casual"),
 ("Shirts","White"):("Top","Shirt","Formal"),
 ("Sweatshirts","Grey"):("Top","Sweatshirt","Casual"),
 ("Tshirts","Blue"):("Top","T-shirt","Casual"),
 ("Jeans","Blue"):("Bottom","Jeans","Casual"),
 ("Trousers","Black"):("Bottom","Trousers","Formal"),
 ("Shorts","Beige"):("Bottom","Shorts","Casual"),
 ("Jeans","Black"):("Bottom","Jeans","Casual"),
 ("Casual Shoes","White"):("Shoes","Sneakers","Casual"),
 ("Formal Shoes","Black"):("Shoes","Dress shoes","Formal")}
out=folder/"outfit-demo"
out.mkdir(exist_ok=True)
rows=[]
for file in sorted(folder.glob("train-*.parquet")):
    for batch in pq.ParquetFile(file).iter_batches(256):
        for row in batch.to_pylist():
            key=row["articleType"],row["baseColour"]
            if key not in targets or row["gender"]!="Men": continue
            title=row["productDisplayName"].lower()
            if key[0]=="Shirts" and ("white" not in title or "formal" not in title):continue
            part,kind,style=targets.pop(key)
            uid="demo-"+str(row["id"])
            print(row["productDisplayName"])
            Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(out/(uid+".jpg"))
            rows.append(dict(id=uid,part=part,labels=dict(Type=kind,Color=key[1],Style=style),
                             image="/api/demo/"+uid))
        if not targets:break
    if not targets:break
assert not targets
(out/"items.json").write_text(json.dumps(rows))

