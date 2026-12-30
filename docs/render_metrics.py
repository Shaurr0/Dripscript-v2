"""Produce the README chart from checked-in evaluation reports, without a plotting dependency."""
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
probes=json.loads((HERE.parent/"reports/probe-results.json").read_text())
rows=[]
for key,title in (("category","Garment type"),("cut","Trouser cut"),("fit","Top fit")):
    r=probes[key]
    rows.append((title,r["sizes"][-1],100*r["zero_shot"]["accuracy"],100*r["probe"]["accuracy"]))
svg=['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 394" role="img" aria-labelledby="title desc">
<title id="title">Accuracy on held-out catalog examples</title>
<desc id="desc">Three linear classifiers improve on zero-shot OpenCLIP. Cut and fit use approximate listing labels.</desc>
<style>text{font-family:Arial,sans-serif;fill:#173b30}.muted{fill:#4c665e;font-size:16px}.num{font-size:19px;font-weight:700}</style>
<rect width="1000" height="394" fill="#f5f6ee" rx="18"/>
<text x="32" y="45" font-size="26" font-weight="bold">Held-out accuracy</text>
<circle cx="580" cy="36" r="7" fill="#fff" stroke="#62746a" stroke-width="3"/>
<text x="597" y="42" font-size="17">Zero-shot CLIP</text>
<circle cx="783" cy="36" r="8" fill="#136850"/>
<text x="800" y="42" font-size="17">Trained classifier</text>''']
for tick in range(0,101,25):
    x=238+tick*6
    svg.append(f'<path d="M{x} 98 V330" stroke="#d0d9d1"/><text x="{x}" y="86" class="muted" text-anchor="middle">{tick}%</text>')
svg.append('<text x="917" y="86" text-anchor="middle" class="muted">Gain (pp)</text>')
for i,(label,n,a,b) in enumerate(rows):
    y=136+76*i
    start,end=238+a*6,238+b*6
    svg.append(f'''<g transform="translate(0 {y})">
    <text x="32" y="0" class="num">{label}</text><text x="32" y="22" class="muted">{n:,} examples</text>
    <path d="M{start} 0 H{end}" stroke="#6eb58c" stroke-width="7"/>
    <circle cx="{start}" r="7" stroke="#62746a" stroke-width="3" fill="#fff"/>
    <circle cx="{end}" r="8" fill="#136850"/>
    <text x="{start}" y="27" class="muted" text-anchor="end">{a:.1f}%</text>
    <text x="{end}" y="-14" class="num" text-anchor="middle">{b:.1f}%</text>
    <text x="917" y="7" text-anchor="middle" class="num">+{b-a:.1f}</text></g>''')
svg.append('''<text x="32" y="367" class="muted">All examples before filtering by confidence. Cut and fit use approximate labels from product listings.</text></svg>''')
(HERE/"metrics.svg").write_text("\n".join(svg)+"\n",encoding="utf-8")
