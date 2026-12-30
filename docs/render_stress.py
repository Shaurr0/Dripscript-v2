"""Render the same photo conditions from both frozen checkpoint reports."""
import json
from pathlib import Path

here=Path(__file__).resolve().parent
reports=[json.loads((here.parent/"reports"/name).read_text()) for name in
         ("parsing-stress.json","parsing-robust-stress.json")]
assert reports[0]["n"]==reports[1]["n"]
rows=[("clean","Original"),("dim_noise","Dim + noise"),("warm_cast","Warm tint"),
      ("blur","Blur"),("mirrored","Mirror")]
svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 460" role="img" aria-labelledby="heading detail">
<title id="heading">Garment mask overlap by photo condition</title>
<desc id="detail">Camera augmentation improved dim and blurred photos, with a small loss on clean photos.</desc>
<style>text{font-family:Arial,sans-serif;font-size:17px;fill:#153b31}.title{font-size:26px;font-weight:bold}.label{font-weight:bold}.small{font-size:15px;fill:#41695c}</style>
<rect width="980" height="460" rx="18" fill="#f5f6ee"/>
<text x="30" y="44" class="title">Garment mask overlap</text>
<rect x="537" y="29" width="18" height="14" rx="3" fill="#9fb7aa"/><text x="564" y="43">First model</text>
<rect x="702" y="29" width="18" height="14" rx="3" fill="#10634e"/><text x="730" y="43">Camera augmentation</text>''']
for n in range(0,81,20):
    x=190+8*n
    svg.append(f'<path d="M{x} 94V396" stroke="#d0d9d1"/><text x="{x}" y="84" class="small" text-anchor="middle">{n}%</text>')
for i,(key,label) in enumerate(rows):
    y=113+i*61
    svg.append(f'<text class="label" x="30" y="{y+15}">{label}</text>')
    for j,(report,color) in enumerate(zip(reports,("#9fb7aa","#10634e"))):
        value=100*report["conditions"][key]["mean_clothing_iou"]
        top=y-9+21*j
        svg.append(f'<rect x="190" y="{top}" width="{8*value:.2f}" height="15" fill="{color}" rx="3"/>')
        svg.append(f'<text x="{200+8*value:.2f}" y="{top+14}">{value:.1f}%</text>')
n=reports[0]["n"]
svg.append(f'<text class="small" x="30" y="434">Mean intersection over union across three clothing classes on the same {n:,} ATR photos per condition. Higher is better.</text></svg>')
(here/"stress.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")
